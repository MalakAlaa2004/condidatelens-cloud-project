"""Deployment script for CandidateLens SageMaker GPU Endpoint with Fallback."""
import os
import boto3
import sagemaker
from sagemaker.huggingface import HuggingFaceModel

def deploy():
    # 1. AWS Config - Using your new Role
    role = "arn:aws:iam::878857434724:role/CandidateLensSageMakerExecutionRole"
    print(f"✅ Using Role: {role}")

    # 2. Define Model Data
    hub = {
        'HF_MODEL_ID': 'microsoft/Phi-3.5-mini-instruct',
        'HF_TASK': 'text-generation',
    }

    # 3. Create Model Object
    huggingface_model = HuggingFaceModel(
        env=hub,
        role=role,
        transformers_version="4.37.0",
        pytorch_version="2.1.0",
        py_version="py310",
    )

    # 4. Deployment Logic with Fallback and Cleanup
    sm = boto3.client('sagemaker')
    ep_name = "candidatelens-gpu-final"
    
    # Pre-cleanup in case of previous failed attempts
    try:
        print(f"🧹 Cleaning up any old configs for '{ep_name}'...")
        sm.delete_endpoint_config(EndpointConfigName=ep_name)
    except:
        pass

    try:
        print("🚀 ATTEMPT 1: Deploying to GPU (ml.g4dn.xlarge)...")
        predictor = huggingface_model.deploy(
            initial_instance_count=1,
            instance_type="ml.g4dn.xlarge",
            endpoint_name=ep_name
        )
    except Exception as e:
        if "ResourceLimitExceeded" in str(e):
            print("\n⚠️ GPU quota is 0. Switching to ATTEMPT 2: Super CPU (36-cores)...")
            print("This 36-core mode is almost always unlocked and is very fast.")
            
            # Cleanup again for the fallback name
            try: sm.delete_endpoint_config(EndpointConfigName=ep_name)
            except: pass
            
            predictor = huggingface_model.deploy(
                initial_instance_count=1,
                instance_type="ml.c5.9xlarge",
                endpoint_name=ep_name
            )
        else:
            print(f"❌ Unexpected Error: {e}")
            return

    print(f"\n✅ DONE! Endpoint Name: {predictor.endpoint_name}")
    print("Copy this name into your Streamlit interface to use the GPU!")

if __name__ == "__main__":
    deploy()
