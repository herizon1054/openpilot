"""NVIDIA CPU input preparation, retained from comma's prototype (MIT)."""
from contextlib import contextmanager
from functools import partial
from importlib import metadata
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from openpilot.selfdrive.alpamayo.inference import sha, trim_startup_heap

# Only the original Config.checkpoint object can claim its prepared assets, even when two runtimes
# use the same on-disk path. The loader thread claims an entry once; its owner always removes it.
_prepared_inputs = {}


def pinned_processor_inputs(root):
  # Other checkpoints can add tokenizer files or templates which AutoProcessor must discover.
  release = json.loads(Path(__file__).with_name('release.json').read_text(encoding='utf-8'))
  if release['revision'] != '34c8c070b1557c8df79ebf3688ed0ff840f339a0':
    return False
  expected = {key.split('/', 1)[1]: value for key, value in release['files'].items() if key.startswith('checkpoint/')}
  if any(path.name not in expected for path in root.iterdir() if not path.name.startswith('.')):
    return False
  inputs = ('config.json', 'model.safetensors.index.json', 'processor_config.json', 'tokenizer_config.json',
            'chat_template.jinja', 'tokenizer.json')
  return all((root/name).is_file() and sha(root/name) == expected[name]['sha256'] for name in inputs)


def supports_prepared_inputs(root):
  if not pinned_processor_inputs(root):
    return False
  try:
    return metadata.version('transformers') == '5.17.0'
  except metadata.PackageNotFoundError:
    return False


def saved_tokenizer(root):
  # AutoTokenizer 5.17 deep-copies the Rust vocabulary, then NVIDIA's get_processor loads a second
  # tokenizer. This release supplies a complete serialized backend and uses the saved left-padded tokenizer.
  from transformers import TokenizersBackend
  options = json.loads((root/'tokenizer_config.json').read_text(encoding='utf-8'))
  options.pop('tokenizer_class')
  tokenizer = TokenizersBackend(tokenizer_file=str(root/'tokenizer.json'), name_or_path=str(root), padding_side='left', **options)
  for name in ('<i0>', '<i1000>', '<i3999>'):
    if tokenizer.backend_tokenizer.token_to_id(name) is None:
      raise ValueError(f'Checkpoint tokenizer is missing required trajectory token {name}')
  if tokenizer.pad_token_id is None:
    raise ValueError('Checkpoint tokenizer must define pad_token_id')
  trim_startup_heap()  # Release the Rust parser's scratch before importing the vision and expert classes.
  return tokenizer


def checkpoint_processor(root, config, tokenizer):
  if tokenizer is None:
    from alpamayo2_edge.config import build_alpamayo2_edge_tokenizer
    from alpamayo2_edge.helper import get_processor
    return get_processor(build_alpamayo2_edge_tokenizer(config._name_or_path), config)
  from transformers import AutoImageProcessor, AutoVideoProcessor
  from transformers.models.cosmos3_edge.processing_cosmos3_edge import Cosmos3EdgeProcessor
  settings, kwargs = Cosmos3EdgeProcessor.get_processor_dict(root)
  components = [AutoImageProcessor.from_pretrained(root), tokenizer, AutoVideoProcessor.from_pretrained(root)]
  return Cosmos3EdgeProcessor.from_args_and_dict(components, settings, **kwargs)


def load_input_assets(root, pinned):
  # Building the NVIDIA config imports the Torch expert/vision implementations. Keep those imports
  # after tokenizer construction, where their resident memory cannot overlap its parsing peak.
  tokenizer = saved_tokenizer(root) if pinned else None
  from alpamayo2_edge.config import Alpamayo2EdgeConfig
  from safetensors import safe_open
  config = Alpamayo2EdgeConfig(**json.loads((root/'config.json').read_text()))
  config._name_or_path = str(root)
  processor = checkpoint_processor(root, config, tokenizer)
  name = 'vlm.model.visual.embeddings.position_embedding.weight'
  index = json.loads((root/'model.safetensors.index.json').read_text())['weight_map']
  with safe_open(root/index[name], framework='pt', device='cpu') as source:
    position_weight = source.get_tensor(name).reshape(16, 16, -1)
  return config, processor, position_weight


@contextmanager
def prepared_input_assets(checkpoint):
  key = id(checkpoint)
  if key in _prepared_inputs:
    raise RuntimeError('Input assets already staged for this runtime')
  _prepared_inputs[key] = load_input_assets(checkpoint, pinned=True)
  try:
    trim_startup_heap()
    yield
    if key in _prepared_inputs:
      raise RuntimeError('Selected runtime did not claim its prepared input assets')
  finally:
    _prepared_inputs.pop(key, None)


class InputAdapter:
  def __init__(self, checkpoint):
    assets = _prepared_inputs.pop(id(checkpoint), None)
    if assets is None:
      root = Path(checkpoint).resolve()
      assets = load_input_assets(root, supports_prepared_inputs(root))
    self.config, self.processor, self.position_weight = assets
    self.tokenizer = self.processor.tokenizer

  def prepare(self, arrays):
    import torch
    from alpamayo2_edge.chat_template import build_conversation
    from alpamayo2_edge.helper import _tokenize_messages
    from alpamayo2_edge.models.delta_tokenizer import DeltaTrajectoryTokenizer
    from alpamayo2_edge.sample import CAMERA_PIXEL_BOUNDS
    from transformers.models.cosmos3_edge.modeling_cosmos3_edge import Cosmos3EdgeModel, Cosmos3EdgeVisionEmbeddings
    data = {k: v if k == 'nav_text' else torch.from_numpy(np.array(v, copy=True)) for k, v in arrays.items()}
    if (data['camera_indices'].tolist() != [1]*5+[6]*5 or data['image_frames'].dtype != torch.uint8 or
        data['image_frames'].shape != (10, 1, 3, 432, 768) or data['ego_history_xyz'].shape != (1, 20, 3) or
        data['ego_history_rot'].shape != (1, 20, 3, 3)):
      raise ValueError('Require the complete calibrated two-front input')
    canonical = dict(data, camera_pixel_bounds=CAMERA_PIXEL_BOUNDS)
    tokenized = _tokenize_messages(build_conversation(canonical), self.processor, include_closed_thinking=True)
    prepared = {'tokenized_data': tokenized, 'ego_history_xyz': data['ego_history_xyz'].unsqueeze(0),
                'ego_history_rot': data['ego_history_rot'].unsqueeze(0)}
    ids = tokenized['input_ids'].clone()
    xyz, rot = prepared['ego_history_xyz'][:, 0], prepared['ego_history_rot'][:, 0]
    history = DeltaTrajectoryTokenizer(pad_origin_at_beginning=False).encode(None, None, xyz, rot)
    ids[ids == self.config.traj_ids['history_pad']] = (history+self.config.traj_ids['history_id0']).flatten()
    rope_model = SimpleNamespace(config=self.config.vlm_config)
    rope_model.get_vision_position_ids = partial(Cosmos3EdgeModel.get_vision_position_ids, rope_model)
    positions, delta = Cosmos3EdgeModel.get_rope_index(rope_model, ids, tokenized['mm_token_type_ids'],
                                                     image_grid_thw=tokenized['image_grid_thw'])
    vision_positions = Cosmos3EdgeVisionEmbeddings.resize_positional_embeddings(self.position_weight, tokenized['image_grid_thw'], 2)
    return prepared, (ids.numpy(), positions.numpy(), int(delta.item()), vision_positions.float().numpy())


def rotary(positions):
  frequencies = 1/(1e8**(np.arange(0, 128, 2, dtype=np.float32)/128))
  angles = positions[..., None].astype(np.float32)*frequencies
  combined = angles[0].copy()
  for axis in (1, 2):
    combined[..., axis:60:3] = angles[axis, ..., axis:60:3]
  combined = np.concatenate((combined, combined), axis=-1)[:, None]
  return np.cos(combined), np.sin(combined)
