import boto3
client = boto3.client('service-quotas')
try:
    response = client.list_service_quotas(ServiceCode='sagemaker')
    quotas = response['Quotas']
    found = False
    for q in quotas:
        if q['Value'] > 0 and 'endpoint' in q['QuotaName'].lower():
            print(f"FOUND: {q['QuotaName']} = {q['Value']}")
            found = True
    if not found:
        print("No endpoint quotas > 0 found.")
except Exception as e:
    print(f"Error: {e}")
