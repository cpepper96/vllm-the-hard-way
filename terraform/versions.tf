terraform {
  required_version = ">= 1.6"

  # Local state (gitignored): one operator per lab environment.

  required_providers {
    # Lambda publishes no official provider. This community one is generated
    # from Lambda's OpenAPI spec (Speakeasy) and covers instances only; last
    # release 0.1.3, October 2024. Pinned exactly because it's 0.x.
    lambda = {
      source  = "squat/lambda"
      version = "= 0.1.3"
    }
  }
}

# Auth comes from the environment only: the provider reads LAMBDA_API_KEY, and
# so does scripts/host.sh (task capacity). Never put the key in tfvars.
provider "lambda" {
  # The provider's built-in default is the old cloud.lambdalabs.com host.
  # Point it at the base URL Lambda documents today.
  server_url = "https://cloud.lambda.com/api/v1/"
}
