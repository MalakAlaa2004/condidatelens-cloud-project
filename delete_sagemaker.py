"""Shutdown script for SageMaker GPU Endpoint to prevent extra charges."""
import boto3

def cleanup():
    client = boto3.client('sagemaker')
    endpoint_name = "candidatelens-gpu-final"
    
    print(f"Stopping and deleting endpoint: {endpoint_name}...")
    try:
        client.delete_endpoint(EndpointName=endpoint_name)
        client.delete_endpoint_config(EndpointConfigName=endpoint_name)
        print("✅ Success. GPU server has been shut down.")
    except Exception as e:
        print(f"❌ Error (maybe it was already deleted?): {e}")

if __name__ == "__main__":
    cleanup()
