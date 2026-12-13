import base64
import hashlib
from io import BytesIO
import json
from pathlib import Path
import shutil
from urllib.request import Request, urlopen

import numpy as np
import onnxruntime as ort
from PIL import Image
import torch

from src.api import encode_grid
from src.data import CIFAR_CLASSES, make_loaders
from src.diffusion import Diffusion
from src.model import make_model

torch.set_num_threads(4)
output = Path('reports/experiments/conditional_class_diagnostic')
output.mkdir(parents=True, exist_ok=False)
shutil.copyfile(__file__, output / 'driver.py')
checkpoint_path = Path('runs/conditional_lr_floor200/epoch_0200.pt')
onnx_path = Path('models/conditional_lr_floor200.onnx')
before = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (checkpoint_path, onnx_path)}
checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
config = checkpoint['config']
train, val, train_idx, val_idx = make_loaders(config['data_root'], 128, 42, 0)
dataset = val.dataset.dataset
assert dataset.classes == ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
with np.load(checkpoint_path.parent / 'split.npz') as split:
    assert np.array_equal(train_idx, split['train']) and np.array_equal(val_idx, split['val'])
for subset in (train.dataset, val.dataset):
    for i in (0, len(subset)//2, len(subset)-1):
        assert subset[i][1] == subset.dataset.targets[subset.indices[i]]
targets = np.array(dataset.targets)
chosen = [int(next(i for i in val_idx if targets[i] == c)) for c in range(10)]
x0 = torch.stack([dataset[i][0] for i in chosen])
truth = torch.arange(10)
noise = torch.randn(x0.shape, generator=torch.Generator().manual_seed(42))
model = make_model(config).eval()
model.load_state_dict(checkpoint['model'])
options = ort.SessionOptions(); options.intra_op_num_threads = 4
session = ort.InferenceSession(str(onnx_path), sess_options=options, providers=['CPUExecutionProvider'])
diffusion = Diffusion(config['diffusion_steps'], config['schedule'])
results = []
with torch.inference_mode():
    for timestep in (0, 100, 500, 999):
        t = torch.full((10,), timestep, dtype=torch.long)
        x = diffusion.add_noise(x0, t, noise)
        predictions = []
        max_error = 0.
        for c in range(10):
            labels = torch.full((10,), c, dtype=torch.long)
            expected = model(x, t, labels)
            actual = session.run(['noise'], {'image': x.numpy(), 'timestep': t.numpy(), 'class_id': labels.numpy()})[0]
            max_error = max(max_error, float(np.abs(actual - expected.numpy()).max()))
            predictions.append(expected)
        assert max_error < 1e-3
        predictions = torch.stack(predictions)
        distances = torch.empty(10, 10)
        for a in range(10):
            for b in range(10):
                distances[a,b] = (predictions[a]-predictions[b]).square().mean().sqrt()
        (output / f'class_rms_t{timestep}.json').write_text(json.dumps(distances.tolist(), indent=2))
        correct = predictions[truth, truth]
        wrong = predictions[(truth+1)%10, truth]
        results.append({'timestep': timestep, 'onnx_max_abs_error': max_error,
            'mean_class_pair_rms': float(distances[~torch.eye(10,dtype=torch.bool)].mean()),
            'cat_dog_rms': float(distances[3,5]),
            'prediction_rms': float(predictions.square().mean().sqrt()),
            'correct_label_noise_mse': float((correct-noise).square().mean()),
            'shifted_label_noise_mse': float((wrong-noise).square().mean())})
with urlopen('http://127.0.0.1:8008/health', timeout=15) as response:
    health = json.load(response)
assert health['status']=='ok' and health['model']==onnx_path.name
assert health['classes'] == [{'id': i, 'name': name} for i,name in enumerate(CIFAR_CLASSES)]
api = []
for c in (0,1,8):
    payload={'seed':42,'steps':50,'count':1,'sampler':'ddim','class_id':c,'super_resolution':False}
    request=Request('http://127.0.0.1:8008/generate', data=json.dumps(payload).encode(), headers={'Content-Type':'application/json'})
    with urlopen(request, timeout=60) as response:
        actual=json.load(response)
    def predict(x,t):
        return torch.from_numpy(session.run(['noise'], {'image':x.numpy(), 'timestep':t.numpy(), 'class_id':np.full(len(x),c,dtype=np.int64)})[0])
    expected = encode_grid((diffusion.sample(predict,count=1,steps=50,seed=42)+1)/2)
    assert actual['image']==expected and actual['class_name']==CIFAR_CLASSES[c]
    Image.open(BytesIO(base64.b64decode(actual['image']))).save(output / f'api_class_{c}.png')
    api.append({'class_id':c,'name':actual['class_name'],'matches_direct_onnx':True})
for name, value in before.items():
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == value
report={'checkpoint_epoch':checkpoint['epoch'],'class_names':list(CIFAR_CLASSES),
    'train_counts':np.bincount(targets[train_idx]).tolist(), 'val_counts':np.bincount(targets[val_idx]).tolist(),
    'data_labels_and_saved_split_match':True,'probe_validation_indices':chosen,
    'probe_noise_seed':42,'timestep_probes':results,'api_checks':api,'weights_unchanged':True,
    'sha256':before,'note':'10 validation images, one per class; noise MSE and class sensitivity are not FID or class accuracy.'}
(output/'result.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
print(json.dumps(report,indent=2,ensure_ascii=False))
