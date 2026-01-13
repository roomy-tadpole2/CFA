# Monitor GPU usage

while ($true) { Clear-Host; nvidia-smi; Start-Sleep -Seconds 2 }

# Monitor log file

Get-Content .\dannce_Nov13_2025.log -Tail 50 -Wait

#torch fix

pip uninstall torch torchvision torchaudio -y

pip install torch==1.13.1+cu118 torchvision==0.14.1+cu118 torchaudio==0.13.1 \
  -f https://download.pytorch.org/whl/torch_stable.html

# 设置 HTTP/HTTPS 代理

$env:http_proxy = "http://127.0.0.1:7890"
$env:https_proxy = "http://127.0.0.1:7890"

# 设置 TensorFlow GPU 内存分配策略

set TF_GPU_ALLOCATOR=cuda_malloc_async

# git cmd

git rm -r --cached .