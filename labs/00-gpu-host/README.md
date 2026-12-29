# Lab 00: The GPU host

| Time | Instance | Cost |
|---|---|---|
| About 40 minutes, 10 of them waiting for Lambda | `gpu_1x_a100_sxm4`, about $1.99 an hour | About $1.50 |

In this lab, you launch a GPU VM and follow one GPU call from a container
down to the kernel. At the end, you can explain how a container gets a GPU,
and how a CUDA 13.2 image runs on an older driver.

## Concepts

**The stack.** Between a model and the GPU, there are four layers of
software. The kernel module is on the host. The CUDA runtime is in the image.
The two layers between them are added to the container at `docker run`.

```
  vllm/vllm-openai image   PyTorch and the CUDA runtime (libcudart, cuBLAS, NCCL)   ← in the image
  libcuda.so               the CUDA driver API, in user space                       ← host's copy, or the image's compat copy
  /dev/nvidia*             device files                                             ← mounted in by the toolkit
  ─────────────────────────────────────────────────────────────── container boundary
  nvidia.ko                the kernel module                                        ← host
  A100
```

Two rules connect the layers:

- `libcuda.so` talks to the kernel module directly, so normally the two have
  exactly the same version. For that reason, `libcuda.so` comes from the
  host. When you run `docker run --gpus all`, the NVIDIA Container Toolkit
  mounts the host's `libcuda.so` and the `/dev/nvidia*` files into the container.
- The CUDA runtime in the image can't be newer than the CUDA version that
  `libcuda.so` supports. `nvidia-smi` shows that limit as `CUDA Version`.

NVIDIA's forward-compatibility package bends both rules. It is a newer
`libcuda.so` that can talk to older kernel modules, on data-center GPUs only.
CUDA images ship it in `/usr/local/cuda/compat`. When a container starts, the
toolkit compares that copy with the host's driver. If the image's copy is
newer, the toolkit makes the container load it first.

**The GPU and the model.** The A100 in these labs has 40 GB of memory. The
model is Nemotron 3.5 Lightning, from NVIDIA, a mixture-of-experts model with
30B parameters. In BF16, at 2 bytes for each parameter, its weights take about
60 GB, which doesn't fit. So the labs serve NVIDIA's 4-bit build,
`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4`, which
takes about 22 GB. The A100 has no 4-bit hardware, so vLLM unpacks the weights
as it uses them. You keep the memory saving.

## Predict

Write down your answers before you continue.

1. The `ubuntu:24.04` image has no NVIDIA software. Can `nvidia-smi` run in it?
2. The vLLM image uses CUDA 13.2. Lambda's driver supports CUDA 12.8. Can
   PyTorch in the vLLM image use the GPU? If it can, which `libcuda.so` does
   it load: the host's copy or the image's compat copy?

## Run

### Launch the instance

Run these `task` commands on your laptop, in this repo.

1. Export your Lambda API key, from the API keys page of the Lambda console.
   Add your SSH public key on the SSH keys page, and note its name.

   ```sh
   export LAMBDA_API_KEY=...
   ```

2. Find a region that has a `gpu_1x_a100_sxm4`, then set `region` and
   `ssh_key_name` in a copy of the example tfvars file.

   ```sh
   task capacity
   cp terraform/terraform.tfvars.example terraform/terraform.tfvars
   ```

3. Create the instance. This takes 3 to 10 minutes.

   ```sh
   task tf:init tf:plan tf:apply
   ```

4. Connect, and set up the host. If your Lambda key isn't a default key
   name, set `SSH_KEY` the first time. `host:bootstrap` adds `ubuntu` to the
   `docker` group, pulls the vLLM image, which is about 10 GB, and copies
   `host/` and `datasets/` to `~/lab` on the host.

   ```sh
   SSH_KEY=~/.ssh/your_lambda_key task host:connect
   task host:bootstrap
   ```

### Follow a GPU call down the stack

From here on, you work on the host. Open a shell there with `task ssh`.

1. **The GPU and the driver.** Note the driver version and `CUDA Version` in
   the header, and the GPU's memory.

   ```sh
   nvidia-smi
   ```

2. **The kernel side.** The kernel module creates the device files. Every
   process reaches the GPU through them. Programs load the user-space library
   as `libcuda.so.1`, which is a symlink. `readlink` prints the real file. Its
   name ends in the driver version from step 1.

   ```sh
   ls /dev/nvidia*
   readlink -f /lib/x86_64-linux-gnu/libcuda.so.1
   ```

3. **Into a container.** Run `nvidia-smi` in an image that has no NVIDIA
   software, first without and then with `--gpus all`. In the second run,
   find the device files and the host's `libcuda.so`, at the same version as in step 2.

   ```sh
   docker run --rm ubuntu:24.04 nvidia-smi -L
   docker run --rm --gpus all ubuntu:24.04 sh -c 'nvidia-smi -L; ls /dev/nvidia*; ls /usr/lib/x86_64-linux-gnu/libcuda.so.*'
   ```

4. **The version gap.** Ask PyTorch in the vLLM image which CUDA version it
   uses, and whether it can use the GPU:

   ```sh
   docker run --rm --gpus all --entrypoint python3 vllm/vllm-openai:v0.35.0 \
     -c 'import torch; print(torch.version.cuda, torch.cuda.is_available())'
   ```

5. **Which `libcuda.so` loaded.** Print the `libcuda.so` file that the
   process mapped into memory. The file name ends in the version of the
   user-space driver. Compare it with the host's version from step 2.

   ```sh
   docker run --rm --gpus all --entrypoint python3 vllm/vllm-openai:v0.35.0 -c \
     'import torch; torch.cuda.init(); print({l.split()[-1] for l in open("/proc/self/maps") if "libcuda.so" in l})'
   ```

## Debrief

<details>
<summary>Open after you write down your predictions</summary>

1. **Yes, with `--gpus all`.** The toolkit mounts the host's `nvidia-smi`,
   `libcuda.so`, and `/dev/nvidia*` into the container. Without `--gpus`, the
   container gets none of them, so `nvidia-smi` isn't found. Every GPU
   container gets its GPU this way, and Kubernetes pods do too.
2. **Yes, through the image's compat copy.** Step 4 prints `13.2 True`. With
   driver 570.148.08, step 5 printed
   `/usr/local/cuda-13.2/compat/libcuda.so.595.58.03`. That is the driver
   version that ships with CUDA 13.2, not the host's. The kernel module is
   still 570. Only the user-space library changed. The toolkit made that
   choice when the container started, so the labs don't set anything for it.

   Don't force `LD_LIBRARY_PATH=/usr/local/cuda/compat` yourself, and don't use
   vLLM's `VLLM_ENABLE_CUDA_COMPATIBILITY=1`, which does the same. Both are
   unconditional. If the host later gets a driver newer than the compat copy,
   they load the older library, and CUDA fails to start.

</details>

## Go further

- Look for GPU faults in the kernel log. On a healthy host, this prints nothing.
  Xid 79 means that the GPU left the PCIe bus. Xid 48, 94, and 95 mean
  memory errors that the GPU couldn't correct.

  ```sh
  sudo dmesg | grep -i xid
  ```

- Print the CDI spec. It lists every file and device that the toolkit adds to
  a GPU container. Podman and the Kubernetes runtimes read this list. Docker's
  `--gpus` flag runs a hook that adds the same files.

  ```sh
  nvidia-ctk --version
  sudo nvidia-ctk cdi generate 2>/dev/null | grep -E 'hostPath:|cuda-compat|driver-version'
  ```

## If something fails

- **`task capacity` shows no region for `gpu_1x_a100_sxm4`.** Try
  `gpu_1x_a100`, the PCIe version, or an H100. Don't pick the A6000 or the
  RTX 6000 because they cost less. NVIDIA supports CUDA forward
  compatibility, which steps 4 and 5 depend on, only on data-center GPUs.
- **`task host:connect` reports `Permission denied`.** Set `SSH_KEY` to the
  private key that matches the public key in the Lambda console.
- **Docker reports `permission denied` on `docker.sock`.** The `docker`
  group applies to new SSH sessions only. Close the shell and open it again.
- **Step 4 prints `False`.** The toolkit didn't load the compat copy. Check
  `nvidia-ctk --version`. Toolkits before 1.17.5 don't always do it. Upgrade
  the toolkit, or install a driver from the 595 branch or newer, which
  supports CUDA 13.2. Then restart the instance.
