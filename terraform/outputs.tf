output "id" {
  value = lambda_instance.gpu.id
}

# scripts/host.sh reads this to write .lab/ssh_config.
output "ip" {
  value = lambda_instance.gpu.ip
}

output "hostname" {
  value = lambda_instance.gpu.hostname
}

output "instance_type" {
  value = lambda_instance.gpu.instance_type.name
}

output "gpus" {
  value = lambda_instance.gpu.instance_type.gpu_description
}

output "region" {
  value = lambda_instance.gpu.region.name
}

output "usd_per_hour" {
  value = lambda_instance.gpu.instance_type.price_cents_per_hour / 100
}
