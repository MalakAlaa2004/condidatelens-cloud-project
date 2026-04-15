$AWS_REGION = "us-east-1"  # Change to your AWS Region
$AWS_ACCOUNT_ID = aws sts get-caller-identity --query Account --output text
$REPO_NAME = "candidatelens-backend"

# 1. Create the repository
aws ecr create-repository --repository-name $REPO_NAME --region $AWS_REGION

# 2. Login to ECR
aws ecr get-login-password --region $AWS_REGION | docker login --username AWS --password-stdin "$AWS_ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com"

# 3. Build the Docker Image
docker build -t $REPO_NAME -f Dockerfile.backend .

# 4. Tag the Image
docker tag ${REPO_NAME}:latest "$AWS_ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com/${REPO_NAME}:latest"

# 5. Push the Image
docker push "$AWS_ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com/${REPO_NAME}:latest"

Write-Host "Done! Your image URI is:"
Write-Host "$AWS_ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com/${REPO_NAME}:latest"
