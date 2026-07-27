# Code Citations

## License: unknown
https://github.com/Enderfga/Enderfga/blob/27956f09cc8c01a9dfb76720c2324e31b946c818/NLP/Finalproject/LMFlow/docker/README.md

```
"No CUDA runtime is found" chỉ là **warning**, không phải lỗi — quantize vẫn chạy được trên CPU. Nhưng với BLIP-1 ViT-B/16 (input 384×384), 500 frames sẽ mất ~15–20 phút trên CPU.

---

## Cách dùng GPU trong WSL2 Docker

### Bước 1 — Kiểm tra prerequisite

Trên **Windows host** (không phải trong WSL):
- NVIDIA driver ≥ 470.76 (kiểm tra: `nvidia-smi` trong PowerShell/CMD)
- Windows 10 21H2+ hoặc Windows 11

### Bước 2 — Cài nvidia-container-toolkit trong WSL2

Chạy trong **WSL2 terminal** (không phải Docker):

```bash
# Thêm NVIDIA package repo
distribution=$(. /etc/os-release; echo $ID$VERSION_ID)
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
    | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg

curl -sL https://nvidia.github.io/libnvidia-container/$distribution/libnvidia-container.list \
    | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
    |
```


## License: unknown
https://github.com/Enderfga/Enderfga/blob/27956f09cc8c01a9dfb76720c2324e31b946c818/NLP/Finalproject/LMFlow/docker/README.md

```
"No CUDA runtime is found" chỉ là **warning**, không phải lỗi — quantize vẫn chạy được trên CPU. Nhưng với BLIP-1 ViT-B/16 (input 384×384), 500 frames sẽ mất ~15–20 phút trên CPU.

---

## Cách dùng GPU trong WSL2 Docker

### Bước 1 — Kiểm tra prerequisite

Trên **Windows host** (không phải trong WSL):
- NVIDIA driver ≥ 470.76 (kiểm tra: `nvidia-smi` trong PowerShell/CMD)
- Windows 10 21H2+ hoặc Windows 11

### Bước 2 — Cài nvidia-container-toolkit trong WSL2

Chạy trong **WSL2 terminal** (không phải Docker):

```bash
# Thêm NVIDIA package repo
distribution=$(. /etc/os-release; echo $ID$VERSION_ID)
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
    | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg

curl -sL https://nvidia.github.io/libnvidia-container/$distribution/libnvidia-container.list \
    | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
    |
```


## License: unknown
https://github.com/Enderfga/Enderfga/blob/27956f09cc8c01a9dfb76720c2324e31b946c818/NLP/Finalproject/LMFlow/docker/README.md

```
"No CUDA runtime is found" chỉ là **warning**, không phải lỗi — quantize vẫn chạy được trên CPU. Nhưng với BLIP-1 ViT-B/16 (input 384×384), 500 frames sẽ mất ~15–20 phút trên CPU.

---

## Cách dùng GPU trong WSL2 Docker

### Bước 1 — Kiểm tra prerequisite

Trên **Windows host** (không phải trong WSL):
- NVIDIA driver ≥ 470.76 (kiểm tra: `nvidia-smi` trong PowerShell/CMD)
- Windows 10 21H2+ hoặc Windows 11

### Bước 2 — Cài nvidia-container-toolkit trong WSL2

Chạy trong **WSL2 terminal** (không phải Docker):

```bash
# Thêm NVIDIA package repo
distribution=$(. /etc/os-release; echo $ID$VERSION_ID)
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
    | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg

curl -sL https://nvidia.github.io/libnvidia-container/$distribution/libnvidia-container.list \
    | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
    |
```


## License: unknown
https://github.com/Enderfga/Enderfga/blob/27956f09cc8c01a9dfb76720c2324e31b946c818/NLP/Finalproject/LMFlow/docker/README.md

```
"No CUDA runtime is found" chỉ là **warning**, không phải lỗi — quantize vẫn chạy được trên CPU. Nhưng với BLIP-1 ViT-B/16 (input 384×384), 500 frames sẽ mất ~15–20 phút trên CPU.

---

## Cách dùng GPU trong WSL2 Docker

### Bước 1 — Kiểm tra prerequisite

Trên **Windows host** (không phải trong WSL):
- NVIDIA driver ≥ 470.76 (kiểm tra: `nvidia-smi` trong PowerShell/CMD)
- Windows 10 21H2+ hoặc Windows 11

### Bước 2 — Cài nvidia-container-toolkit trong WSL2

Chạy trong **WSL2 terminal** (không phải Docker):

```bash
# Thêm NVIDIA package repo
distribution=$(. /etc/os-release; echo $ID$VERSION_ID)
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
    | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg

curl -sL https://nvidia.github.io/libnvidia-container/$distribution/libnvidia-container.list \
    | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
    |
```


## License: unknown
https://github.com/Enderfga/Enderfga/blob/27956f09cc8c01a9dfb76720c2324e31b946c818/NLP/Finalproject/LMFlow/docker/README.md

```
"No CUDA runtime is found" chỉ là **warning**, không phải lỗi — quantize vẫn chạy được trên CPU. Nhưng với BLIP-1 ViT-B/16 (input 384×384), 500 frames sẽ mất ~15–20 phút trên CPU.

---

## Cách dùng GPU trong WSL2 Docker

### Bước 1 — Kiểm tra prerequisite

Trên **Windows host** (không phải trong WSL):
- NVIDIA driver ≥ 470.76 (kiểm tra: `nvidia-smi` trong PowerShell/CMD)
- Windows 10 21H2+ hoặc Windows 11

### Bước 2 — Cài nvidia-container-toolkit trong WSL2

Chạy trong **WSL2 terminal** (không phải Docker):

```bash
# Thêm NVIDIA package repo
distribution=$(. /etc/os-release; echo $ID$VERSION_ID)
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
    | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg

curl -sL https://nvidia.github.io/libnvidia-container/$distribution/libnvidia-container.list \
    | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
    |
```


## License: unknown
https://github.com/Enderfga/Enderfga/blob/27956f09cc8c01a9dfb76720c2324e31b946c818/NLP/Finalproject/LMFlow/docker/README.md

```
"No CUDA runtime is found" chỉ là **warning**, không phải lỗi — quantize vẫn chạy được trên CPU. Nhưng với BLIP-1 ViT-B/16 (input 384×384), 500 frames sẽ mất ~15–20 phút trên CPU.

---

## Cách dùng GPU trong WSL2 Docker

### Bước 1 — Kiểm tra prerequisite

Trên **Windows host** (không phải trong WSL):
- NVIDIA driver ≥ 470.76 (kiểm tra: `nvidia-smi` trong PowerShell/CMD)
- Windows 10 21H2+ hoặc Windows 11

### Bước 2 — Cài nvidia-container-toolkit trong WSL2

Chạy trong **WSL2 terminal** (không phải Docker):

```bash
# Thêm NVIDIA package repo
distribution=$(. /etc/os-release; echo $ID$VERSION_ID)
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
    | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg

curl -sL https://nvidia.github.io/libnvidia-container/$distribution/libnvidia-container.list \
    | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
    |
```


## License: unknown
https://github.com/Enderfga/Enderfga/blob/27956f09cc8c01a9dfb76720c2324e31b946c818/NLP/Finalproject/LMFlow/docker/README.md

```
"No CUDA runtime is found" chỉ là **warning**, không phải lỗi — quantize vẫn chạy được trên CPU. Nhưng với BLIP-1 ViT-B/16 (input 384×384), 500 frames sẽ mất ~15–20 phút trên CPU.

---

## Cách dùng GPU trong WSL2 Docker

### Bước 1 — Kiểm tra prerequisite

Trên **Windows host** (không phải trong WSL):
- NVIDIA driver ≥ 470.76 (kiểm tra: `nvidia-smi` trong PowerShell/CMD)
- Windows 10 21H2+ hoặc Windows 11

### Bước 2 — Cài nvidia-container-toolkit trong WSL2

Chạy trong **WSL2 terminal** (không phải Docker):

```bash
# Thêm NVIDIA package repo
distribution=$(. /etc/os-release; echo $ID$VERSION_ID)
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
    | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg

curl -sL https://nvidia.github.io/libnvidia-container/$distribution/libnvidia-container.list \
    | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
    |
```


## License: unknown
https://github.com/Enderfga/Enderfga/blob/27956f09cc8c01a9dfb76720c2324e31b946c818/NLP/Finalproject/LMFlow/docker/README.md

```
"No CUDA runtime is found" chỉ là **warning**, không phải lỗi — quantize vẫn chạy được trên CPU. Nhưng với BLIP-1 ViT-B/16 (input 384×384), 500 frames sẽ mất ~15–20 phút trên CPU.

---

## Cách dùng GPU trong WSL2 Docker

### Bước 1 — Kiểm tra prerequisite

Trên **Windows host** (không phải trong WSL):
- NVIDIA driver ≥ 470.76 (kiểm tra: `nvidia-smi` trong PowerShell/CMD)
- Windows 10 21H2+ hoặc Windows 11

### Bước 2 — Cài nvidia-container-toolkit trong WSL2

Chạy trong **WSL2 terminal** (không phải Docker):

```bash
# Thêm NVIDIA package repo
distribution=$(. /etc/os-release; echo $ID$VERSION_ID)
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
    | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg

curl -sL https://nvidia.github.io/libnvidia-container/$distribution/libnvidia-container.list \
    | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
    |
```


## License: unknown
https://github.com/Enderfga/Enderfga/blob/27956f09cc8c01a9dfb76720c2324e31b946c818/NLP/Finalproject/LMFlow/docker/README.md

```
"No CUDA runtime is found" chỉ là **warning**, không phải lỗi — quantize vẫn chạy được trên CPU. Nhưng với BLIP-1 ViT-B/16 (input 384×384), 500 frames sẽ mất ~15–20 phút trên CPU.

---

## Cách dùng GPU trong WSL2 Docker

### Bước 1 — Kiểm tra prerequisite

Trên **Windows host** (không phải trong WSL):
- NVIDIA driver ≥ 470.76 (kiểm tra: `nvidia-smi` trong PowerShell/CMD)
- Windows 10 21H2+ hoặc Windows 11

### Bước 2 — Cài nvidia-container-toolkit trong WSL2

Chạy trong **WSL2 terminal** (không phải Docker):

```bash
# Thêm NVIDIA package repo
distribution=$(. /etc/os-release; echo $ID$VERSION_ID)
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
    | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg

curl -sL https://nvidia.github.io/libnvidia-container/$distribution/libnvidia-container.list \
    | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
    | sudo tee /etc/apt/
```


## License: unknown
https://github.com/Enderfga/Enderfga/blob/27956f09cc8c01a9dfb76720c2324e31b946c818/NLP/Finalproject/LMFlow/docker/README.md

```
"No CUDA runtime is found" chỉ là **warning**, không phải lỗi — quantize vẫn chạy được trên CPU. Nhưng với BLIP-1 ViT-B/16 (input 384×384), 500 frames sẽ mất ~15–20 phút trên CPU.

---

## Cách dùng GPU trong WSL2 Docker

### Bước 1 — Kiểm tra prerequisite

Trên **Windows host** (không phải trong WSL):
- NVIDIA driver ≥ 470.76 (kiểm tra: `nvidia-smi` trong PowerShell/CMD)
- Windows 10 21H2+ hoặc Windows 11

### Bước 2 — Cài nvidia-container-toolkit trong WSL2

Chạy trong **WSL2 terminal** (không phải Docker):

```bash
# Thêm NVIDIA package repo
distribution=$(. /etc/os-release; echo $ID$VERSION_ID)
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
    | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg

curl -sL https://nvidia.github.io/libnvidia-container/$distribution/libnvidia-container.list \
    | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
    | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

sudo apt
```


## License: unknown
https://github.com/Enderfga/Enderfga/blob/27956f09cc8c01a9dfb76720c2324e31b946c818/NLP/Finalproject/LMFlow/docker/README.md

```
"No CUDA runtime is found" chỉ là **warning**, không phải lỗi — quantize vẫn chạy được trên CPU. Nhưng với BLIP-1 ViT-B/16 (input 384×384), 500 frames sẽ mất ~15–20 phút trên CPU.

---

## Cách dùng GPU trong WSL2 Docker

### Bước 1 — Kiểm tra prerequisite

Trên **Windows host** (không phải trong WSL):
- NVIDIA driver ≥ 470.76 (kiểm tra: `nvidia-smi` trong PowerShell/CMD)
- Windows 10 21H2+ hoặc Windows 11

### Bước 2 — Cài nvidia-container-toolkit trong WSL2

Chạy trong **WSL2 terminal** (không phải Docker):

```bash
# Thêm NVIDIA package repo
distribution=$(. /etc/os-release; echo $ID$VERSION_ID)
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
    | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg

curl -sL https://nvidia.github.io/libnvidia-container/$distribution/libnvidia-container.list \
    | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
    | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

sudo apt update &&
```


## License: unknown
https://github.com/Enderfga/Enderfga/blob/27956f09cc8c01a9dfb76720c2324e31b946c818/NLP/Finalproject/LMFlow/docker/README.md

```
"No CUDA runtime is found" chỉ là **warning**, không phải lỗi — quantize vẫn chạy được trên CPU. Nhưng với BLIP-1 ViT-B/16 (input 384×384), 500 frames sẽ mất ~15–20 phút trên CPU.

---

## Cách dùng GPU trong WSL2 Docker

### Bước 1 — Kiểm tra prerequisite

Trên **Windows host** (không phải trong WSL):
- NVIDIA driver ≥ 470.76 (kiểm tra: `nvidia-smi` trong PowerShell/CMD)
- Windows 10 21H2+ hoặc Windows 11

### Bước 2 — Cài nvidia-container-toolkit trong WSL2

Chạy trong **WSL2 terminal** (không phải Docker):

```bash
# Thêm NVIDIA package repo
distribution=$(. /etc/os-release; echo $ID$VERSION_ID)
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
    | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg

curl -sL https://nvidia.github.io/libnvidia-container/$distribution/libnvidia-container.list \
    | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
    | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

sudo apt update &&
```

