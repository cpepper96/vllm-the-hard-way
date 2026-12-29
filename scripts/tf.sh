#!/usr/bin/env bash
# Terraform for the one Lambda GPU instance.
#   tf.sh init | plan | apply | destroy
# shellcheck source-path=SCRIPTDIR source=common.sh
source "$(dirname "$0")/common.sh"
need terraform

case "${1:-}" in
  init)
    tf init
    ;;
  plan)
    need_lambda_key
    [[ -f terraform/terraform.tfvars ]] || \
      die "cp terraform/terraform.tfvars.example terraform/terraform.tfvars, then set region and ssh_key_name"
    tf fmt
    tf validate
    tf plan -out=plan.tfplan
    ;;
  apply)
    need_lambda_key
    [[ -f terraform/plan.tfplan ]] || die "no saved plan; run: task tf:plan"
    # A replaced instance comes back on a new IP; drop the old connection.
    ssh_close
    tf apply plan.tfplan
    rm -f terraform/plan.tfplan
    echo "next: task host:connect"
    ;;
  destroy)
    need_lambda_key
    ssh_close
    tf destroy
    ;;
  *)
    die "usage: $0 init|plan|apply|destroy"
    ;;
esac
