# Deploying ChurnOps to AWS

This guide sets up the ECR repository, the EC2 instance and the GitHub Actions secrets so every push to `main` builds, tests and deploys the API.

## Values you will choose or copy

Anything shown in `<angle brackets>` below must be replaced with your own value.

| Value | Where it comes from | Example |
|---|---|---|
| `<region>` | The AWS region you use for S3 | `us-east-1` |
| `<ec2-public-ip>` | The Elastic IP you attach to the instance (step 3) | `54.210.12.34` |
| `<key-file>.pem` | The key pair you download when launching the instance | `churnops-key.pem` |

The ECR repository name is fixed as `churnops-api` throughout.

## 1. Create the ECR repository

AWS Console → **Elastic Container Registry** → **Create repository**.

- Visibility: **Private**
- Name: `churnops-api`
- Region: the same region as your S3 bucket

## 2. Give the IAM user permission to push images

AWS Console → **IAM** → **Users** → your IAM user → **Add permissions** → **Create inline policy** → **JSON**, then paste:

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Action": "ecr:GetAuthorizationToken",
      "Resource": "*"
    },
    {
      "Effect": "Allow",
      "Action": [
        "ecr:BatchCheckLayerAvailability",
        "ecr:InitiateLayerUpload",
        "ecr:UploadLayerPart",
        "ecr:CompleteLayerUpload",
        "ecr:PutImage",
        "ecr:BatchGetImage",
        "ecr:GetDownloadUrlForLayer"
      ],
      "Resource": "arn:aws:ecr:*:*:repository/churnops-api"
    }
  ]
}
```

Nothing in this policy needs replacing. `GetAuthorizationToken` must use `"*"`; AWS does not allow it to be scoped to a repository.

## 3. Launch the EC2 instance

**3a. Create an IAM role for the instance** so it can pull images without storing keys on the server:
IAM → **Roles** → **Create role** → Trusted entity: **AWS service**, use case **EC2** → attach the managed policy **AmazonEC2ContainerRegistryReadOnly** → name it `churnops-ec2-role`.

**3b. Launch the instance:** EC2 → **Launch instance**

- AMI: **Amazon Linux 2023**
- Instance type: a free-tier eligible type such as `t3.micro`
- Key pair: create a new one and download the `.pem` file (you cannot download it again later)
- Network settings → security group rules:
  - SSH, port 22, source `0.0.0.0/0` (GitHub's runners use changing IPs; access still requires the private key)
  - HTTP, port 80, source `0.0.0.0/0`
- Advanced details → **IAM instance profile**: `churnops-ec2-role`

**3c. Attach an Elastic IP** so the address doesn't change when the instance restarts:
EC2 → **Elastic IPs** → **Allocate** → select it → **Associate** → choose your instance. This address is your `<ec2-public-ip>`.

**3d. Install Docker on the instance.** From your Mac, in the folder containing the key file:

```bash
chmod 400 <key-file>.pem
scp -i <key-file>.pem scripts/ec2_setup.sh ec2-user@<ec2-public-ip>:~
ssh -i <key-file>.pem ec2-user@<ec2-public-ip> 'bash ec2_setup.sh'
```

## 4. Configure GitHub

In your repository: **Settings** → **Secrets and variables** → **Actions**.

**Secrets** tab (values are hidden after saving):

| Name | Value |
|---|---|
| `AWS_ACCESS_KEY_ID` | The IAM user's access key ID |
| `AWS_SECRET_ACCESS_KEY` | The IAM user's secret access key |
| `EC2_SSH_KEY` | The full contents of `<key-file>.pem`, including the `BEGIN` and `END` lines |

To copy the key contents on a Mac: `pbcopy < <key-file>.pem`, then paste.

**Variables** tab:

| Name | Value |
|---|---|
| `AWS_REGION` | `<region>` |
| `ECR_REPOSITORY` | `churnops-api` |
| `EC2_HOST` | `<ec2-public-ip>` |

`EC2_USER` is optional and defaults to `ec2-user`. If `EC2_HOST` is not set, the pipeline still builds and pushes the image but skips the deploy job.

## 5. Deploy

Push to `main`, or run the workflow manually from the **Actions** tab → **CI/CD** → **Run workflow**. When it finishes, the run summary shows the live URL:

- Test page: `http://<ec2-public-ip>/`
- API docs: `http://<ec2-public-ip>/docs`

## Costs and cleanup

A running instance and its public IPv4 address are billed by the hour. Stop the instance when you don't need the live endpoint. Release the Elastic IP only when you're finished with the project, because releasing it gives up the address.
