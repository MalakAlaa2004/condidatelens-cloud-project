"""Deployment script for CandidateLens SageMaker GPU Endpoint."""
import os
import boto3
import sagemaker
from sagemaker.huggingface import HuggingFaceModel

def deploy():
    # 1. AWS Config
    iam_client = boto3.client('iam')
    try:
        # Tries to find the execution role usually created during AWS setup
        role = iam_client.get_role(RoleName='SageMakerExecutionRole')['Role']['Arn']
    except:
        print("Waiting for you to provide a SageMaker Role ARN in the script...")
        return

    print(f"Deploying to SageMaker using role: {role}")

    # 2. Define Model (Phi-3.5 on GPU)
    hub = {
        'HF_MODEL_ID': 'microsoft/Phi-3.5-mini-instruct',
        'HF_TASK': 'text-generation',
        'HF_MODEL_REVISION': 'main'
    }

    # 3. Create Model Object
    huggingface_model = HuggingFaceModel(
        env=hub,
        role=role,
        transformers_version="4.37.0",
        pytorch_version="2.1.0",
        py_version="py310",
    )

    # 4. Deploy to ml.g4dn.xlarge ($0.73/hr)
    print("🚀 Deployment started. AWS is provisioning a T4 GPU server...")
    print("This will take ~8 minutes. Please wait.")
    
    predictor = huggingface_model.deploy(
        initial_instance_count=1,
        instance_type="ml.g4dn.xlarge",
        endpoint_name="candidatelens-gpu-final"
    )

    print(f"\n✅ DONE! Endpoint Name: {predictor.endpoint_name}")
    print("Copy this name into your Streamlit interface to use the GPU!")

if __name__ == "__main__":
    deploy()
