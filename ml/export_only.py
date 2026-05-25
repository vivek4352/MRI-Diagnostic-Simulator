import torch
import torch.nn as nn
from torchvision import models

def build_resnet18(num_classes=4):
    model = models.resnet18(weights=None)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, num_classes)
    return model

model = build_resnet18(num_classes=4)
model.load_state_dict(torch.load('best_model.pth'))
model.eval()

dummy_input = torch.randn(1, 3, 224, 224, requires_grad=False)
model = model.to('cpu')
dummy_input = dummy_input.to('cpu')

print("Exporting model to ONNX format...")
# Use fallback=True to use the older TorchScript exporter which packages weights into a single file (< 2GB)
torch.onnx.export(
    model,
    dummy_input,
    '../public/mri_model.onnx',
    export_params=True,
    opset_version=11,
    do_constant_folding=True,
    input_names=['input'],
    output_names=['output'],
    dynamic_axes={
        'input': {0: 'batch_size'},
        'output': {0: 'batch_size'}
    }
)
print("Model exported successfully!")
