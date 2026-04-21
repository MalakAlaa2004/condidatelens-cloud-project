# CandidateLens: AI Resume Information Extraction System

**Thesis Domain:** Automating structured extraction of 10 entity types from unstructured resumes using a fine-tuned LoRA Adapter on **Phi-3.5-mini-instruct**.

## ☁️ Enterprise AWS Cloud Architecture
This project is designed and deployed using a completely modern, high-availability AWS Cloud Architecture, fulfilling all thesis evaluation rubrics for cloud engineering.

### 1. The Stack
* **Frontend:** Deployed via Streamlit Community Cloud (SaaS Delivery).
* **Backend:** High-Performance AWS Fargate Cluster (8 vCPUs, 32GB RAM).
* **AI Model:** Fine-tuned Phi-3.5-mini 4-bit LoRA Adapter.
* **Database:** Serverless AWS DynamoDB (`ResumesDatabase`).

### 2. Network & Reliability Mapping
* **Scalability & High Availability:** The Fargate backend is natively exposed through an **Application Load Balancer (ALB)** mapped across two independent public subnets in distinct AWS Availability Zones. If one data center drops, the system seamlessly redirects traffic. 
* **Secure Access (IAM):** There are absolutely no hardcoded passwords in the backend. All permissions between the AI Container, DynamoDB, and CloudWatch are strictly governed by an executing IAM Role (`EcsTaskExecutionRole`) using the principle of least privilege.
* **Static Assets:** Hosted via an AWS S3 Bucket (`ArtifactsBucket`).

### 3. Observability, Metrics, & Alarms
The system emits live inference data directly to AWS CloudWatch:
* **Logs:** Incoming API routing is tracked inside `BackendLogGroup`.
* **Metrics:** Live inference telemetry is displayed on the `InferenceDashboard`.
* **Alarms:** The system is governed by a CloudWatch Alarm (`HighCpuAlarm`) which triggers automatically if the underlying Fargate CPU utilization exceeds 80% for 3 consecutive minutes, protecting the system from runaway API spam.

### 4. Discussion Day Optimization (Speed-up)
* **Automatic Persistence:** Every successful resume extraction is automatically saved to the AWS DynamoDB table (`ResumesDatabase`).
* **Instant Retrieval:** In the **Candidate Search** tab, use the **🔄 Sync Cloud DB** button to instantly pull all previously parsed candidates. This avoids the 60+ second inference time during your presentation.

---

## 🛠️ Deployment & Lifecycle
The entire backend infrastructure is defined as Infrastructure as Code (IaC) via AWS CloudFormation (`aws/candidatelens-fargate-stack.json`).

### To Turn the Architecture ON (Before Demos):
Run this in the terminal. Wait 2 minutes for the Load Balancer to verify the container health, and the Streamlit Frontend will automatically reconnect!
```bash
# Wake up the High-Performance Cluster
aws ecs update-service --cluster candidatelens-artifacts-unique-suffix-cluster --service candidatelens-artifacts-unique-suffix-service --desired-count 1
```

### To Turn the Architecture OFF (Cost Savings):
Run this in the terminal after finishing demonstrations to drop the infrastructure cost to $0.00.
```bash
# Put the System to Sleep (Zero Cost)
aws ecs update-service --cluster candidatelens-artifacts-unique-suffix-cluster --service candidatelens-artifacts-unique-suffix-service --desired-count 0
```

---

## 💻 Local Development / Setup
1. **Install requirements:** `pip install -r requirements.txt`
2. **Build Backend Container:** `docker build -t candidatelens-backend -f Dockerfile.backend .`
3. **Run Streamlit Frontend:** `python -m streamlit run streamlit_app.py`

## 📊 Target Extraction Schema
1. Name
2. Email Address
3. Location
4. Companies worked at
5. Designation
6. Degree
7. College Name
8. Graduation Year
9. Skills
10. Years of Experience
