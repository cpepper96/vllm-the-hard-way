variable "name" {
  description = "Instance name shown in the Lambda console."
  type        = string
  default     = "vllm-the-hard-way"
}

variable "region" {
  description = "Lambda region, e.g. us-east-1. Capacity moves around: `task capacity` lists where your instance type can launch right now."
  type        = string
}

variable "instance_type" {
  description = "Lambda instance type. The labs are written for gpu_1x_a100_sxm4. Changing it replaces the instance."
  type        = string
  default     = "gpu_1x_a100_sxm4"

  validation {
    condition     = startswith(var.instance_type, "gpu_")
    error_message = "instance_type must be a Lambda GPU instance type (gpu_...)."
  }

  validation {
    # The labs pull the x86_64 vllm/vllm-openai image.
    condition     = !strcontains(var.instance_type, "gh200")
    error_message = "GH200 instances are arm64; the labs assume an x86_64 host."
  }
}

variable "ssh_key_name" {
  description = "Name of an SSH public key already registered in the Lambda console (SSH keys page). Lambda allows exactly one per instance."
  type        = string
}
