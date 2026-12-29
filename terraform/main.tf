# One GPU VM. Everything else (Docker, the vLLM container, the monitoring) is
# set up by hand over SSH, so changing a vLLM flag never touches Terraform.
#
# Lambda instances can't be stopped, only terminated: this bills from launch
# until `task tf:destroy`. Every attribute forces replacement (the API has no
# update), so editing instance_type or region in tfvars means a new VM with a
# new IP and an empty weight cache.
resource "lambda_instance" "gpu" {
  name               = var.name
  region_name        = var.region
  instance_type_name = var.instance_type
  ssh_key_names      = [var.ssh_key_name]

  # Block until the API reports "active" (the provider polls every 30s).
  # sshd can lag a minute behind that; `task host:connect` waits for it.
  wait = true
  timeouts = {
    create = "30m"
  }
}
