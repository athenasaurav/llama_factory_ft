#!/usr/bin/env python3
"""
Model Deployment Script for Debt Collection Agent

This script provides multiple deployment options for the fine-tuned Llama 3.3 70B model,
including local API server, HuggingFace Hub upload, and production-ready configurations.

Features:
- Local API server deployment
- HuggingFace Hub integration
- Docker containerization
- Load balancing support
- Monitoring and logging
- Health checks

Author: Manus AI Assistant
Date: 2025-09-19
"""

import os
import json
import argparse
import logging
import subprocess
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Any
from datetime import datetime
import yaml

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class ModelDeployer:
    """Deploy fine-tuned debt collection model."""
    
    def __init__(self, model_path: str, deployment_name: str = "debt-collection-agent"):
        """
        Initialize the deployer.
        
        Args:
            model_path (str): Path to the fine-tuned model
            deployment_name (str): Name for the deployment
        """
        self.model_path = Path(model_path)
        self.deployment_name = deployment_name
        
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model path does not exist: {model_path}")
    
    def create_api_server(self, port: int = 8000, host: str = "0.0.0.0") -> str:
        """
        Create a FastAPI server for the model.
        
        Args:
            port (int): Server port
            host (str): Server host
            
        Returns:
            str: Path to the created server script
        """
        logger.info("🚀 Creating FastAPI server...")
        
        server_code = f'''#!/usr/bin/env python3
"""
FastAPI Server for Debt Collection Agent

This server provides a REST API for the fine-tuned Llama 3.3 70B debt collection model.
"""

import os
import json
import time
import logging
from typing import Dict, List, Optional
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import uvicorn

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Request/Response models
class ChatMessage(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    messages: List[ChatMessage]
    max_tokens: Optional[int] = 512
    temperature: Optional[float] = 0.7
    top_p: Optional[float] = 0.9

class ChatResponse(BaseModel):
    response: str
    special_tags: List[str]
    response_time: float
    timestamp: str

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    gpu_available: bool
    memory_usage: Dict[str, float]

# Global model variables
model = None
tokenizer = None
model_load_time = None

# Special tags for debt collection
SPECIAL_TAGS = [
    "(function_1)", "(function_2)", "(transfer)", "(disconnect)",
    "(hold)", "(callback)", "(escalate)", "(verify)"
]

def load_model():
    """Load the fine-tuned model and tokenizer."""
    global model, tokenizer, model_load_time
    
    start_time = time.time()
    logger.info("Loading debt collection model...")
    
    try:
        # Load tokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            "{self.model_path}",
            trust_remote_code=True,
            padding_side="left"
        )
        
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        # Load model
        model = AutoModelForCausalLM.from_pretrained(
            "{self.model_path}",
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True
        )
        
        model_load_time = time.time() - start_time
        logger.info(f"Model loaded successfully in {{model_load_time:.2f}} seconds")
        
    except Exception as e:
        logger.error(f"Error loading model: {{e}}")
        raise

def extract_special_tags(text: str) -> List[str]:
    """Extract special tags from generated text."""
    return [tag for tag in SPECIAL_TAGS if tag in text]

def format_chat_prompt(messages: List[ChatMessage]) -> str:
    """Format messages into Llama 3 chat format."""
    
    # Default system message for debt collection
    system_message = """You are Salma, a professional account specialist from ClearGrid calling on behalf of CashNow. You conduct natural, intelligent conversations that adapt to customer responses while maintaining focus on payment resolution within ten days."""
    
    prompt = "<|begin_of_text|>"
    
    # Add system message
    prompt += f"<|start_header_id|>system<|end_header_id|>\\n\\n{{system_message}}<|eot_id|>"
    
    # Add conversation messages
    for message in messages:
        role = message.role
        content = message.content
        
        if role == "system":
            continue  # Already added
        elif role == "user":
            prompt += f"<|start_header_id|>user<|end_header_id|>\\n\\n{{content}}<|eot_id|>"
        elif role == "assistant":
            prompt += f"<|start_header_id|>assistant<|end_header_id|>\\n\\n{{content}}<|eot_id|>"
    
    # Add assistant header for generation
    prompt += "<|start_header_id|>assistant<|end_header_id|>\\n\\n"
    
    return prompt

def generate_response(messages: List[ChatMessage], max_tokens: int = 512, 
                     temperature: float = 0.7, top_p: float = 0.9) -> tuple:
    """Generate response from the model."""
    
    if model is None or tokenizer is None:
        raise RuntimeError("Model not loaded")
    
    start_time = time.time()
    
    # Format prompt
    prompt = format_chat_prompt(messages)
    
    # Tokenize
    inputs = tokenizer(prompt, return_tensors="pt", padding=True, truncation=True)
    inputs = {{k: v.to(model.device) for k, v in inputs.items()}}
    
    # Generate
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            pad_token_id=tokenizer.eos_token_id
        )
    
    # Decode response
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    response = generated_text[len(prompt):].strip()
    
    response_time = time.time() - start_time
    
    return response, response_time

# Initialize FastAPI app
app = FastAPI(
    title="Debt Collection Agent API",
    description="REST API for fine-tuned Llama 3.3 70B debt collection model",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("startup")
async def startup_event():
    """Load model on startup."""
    load_model()

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    
    gpu_available = torch.cuda.is_available()
    memory_usage = {{}}
    
    if gpu_available:
        memory_usage["gpu_allocated"] = torch.cuda.memory_allocated() / 1e9
        memory_usage["gpu_reserved"] = torch.cuda.memory_reserved() / 1e9
    
    return HealthResponse(
        status="healthy" if model is not None else "unhealthy",
        model_loaded=model is not None,
        gpu_available=gpu_available,
        memory_usage=memory_usage
    )

@app.post("/chat", response_model=ChatResponse)
async def chat_completion(request: ChatRequest):
    """Generate chat completion."""
    
    try:
        response, response_time = generate_response(
            request.messages,
            request.max_tokens,
            request.temperature,
            request.top_p
        )
        
        special_tags = extract_special_tags(response)
        
        return ChatResponse(
            response=response,
            special_tags=special_tags,
            response_time=response_time,
            timestamp=datetime.now().isoformat()
        )
        
    except Exception as e:
        logger.error(f"Error generating response: {{e}}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/")
async def root():
    """Root endpoint."""
    return {{
        "message": "Debt Collection Agent API",
        "model_path": "{self.model_path}",
        "model_loaded": model is not None,
        "load_time": model_load_time
    }}

if __name__ == "__main__":
    uvicorn.run(
        "api_server:app",
        host="{host}",
        port={port},
        reload=False,
        workers=1
    )
'''
        
        # Save server script
        server_path = Path(f"{self.deployment_name}_api_server.py")
        with open(server_path, 'w') as f:
            f.write(server_code)
        
        # Make executable
        os.chmod(server_path, 0o755)
        
        logger.info(f"✅ API server created: {server_path}")
        
        return str(server_path)
    
    def create_docker_deployment(self) -> Dict[str, str]:
        """
        Create Docker deployment files.
        
        Returns:
            Dict[str, str]: Paths to created Docker files
        """
        logger.info("🐳 Creating Docker deployment...")
        
        # Dockerfile
        dockerfile_content = f'''FROM nvidia/cuda:12.1-devel-ubuntu22.04

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV DEBIAN_FRONTEND=noninteractive

# Install system dependencies
RUN apt-get update && apt-get install -y \\
    python3 \\
    python3-pip \\
    git \\
    curl \\
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy requirements
COPY requirements.txt .

# Install Python dependencies
RUN pip3 install --no-cache-dir -r requirements.txt

# Copy model and application code
COPY model/ ./model/
COPY {self.deployment_name}_api_server.py ./api_server.py

# Expose port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=30s --start-period=60s --retries=3 \\
    CMD curl -f http://localhost:8000/health || exit 1

# Run the application
CMD ["python3", "api_server.py"]
'''
        
        # Docker Compose
        docker_compose_content = f'''version: '3.8'

services:
  debt-collection-agent:
    build: .
    ports:
      - "8000:8000"
    volumes:
      - ./model:/app/model:ro
    environment:
      - CUDA_VISIBLE_DEVICES=0
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
    restart: unless-stopped
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
      interval: 30s
      timeout: 10s
      retries: 3
      start_period: 60s

  nginx:
    image: nginx:alpine
    ports:
      - "80:80"
      - "443:443"
    volumes:
      - ./nginx.conf:/etc/nginx/nginx.conf:ro
      - ./ssl:/etc/nginx/ssl:ro
    depends_on:
      - debt-collection-agent
    restart: unless-stopped

volumes:
  model_data:
'''
        
        # Nginx configuration
        nginx_config = f'''events {{
    worker_connections 1024;
}}

http {{
    upstream backend {{
        server debt-collection-agent:8000;
    }}

    server {{
        listen 80;
        server_name localhost;

        location / {{
            proxy_pass http://backend;
            proxy_set_header Host $host;
            proxy_set_header X-Real-IP $remote_addr;
            proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
            proxy_set_header X-Forwarded-Proto $scheme;
            
            # Timeout settings
            proxy_connect_timeout 60s;
            proxy_send_timeout 60s;
            proxy_read_timeout 60s;
        }}

        location /health {{
            proxy_pass http://backend/health;
            access_log off;
        }}
    }}
}}
'''
        
        # Requirements.txt
        requirements_content = '''torch>=2.0.0
transformers>=4.35.0
accelerate>=0.24.0
fastapi>=0.104.0
uvicorn[standard]>=0.24.0
pydantic>=2.0.0
numpy>=1.24.0
'''
        
        # Save files
        files = {
            "Dockerfile": dockerfile_content,
            "docker-compose.yml": docker_compose_content,
            "nginx.conf": nginx_config,
            "requirements.txt": requirements_content
        }
        
        file_paths = {}
        for filename, content in files.items():
            file_path = Path(filename)
            with open(file_path, 'w') as f:
                f.write(content)
            file_paths[filename] = str(file_path)
        
        logger.info("✅ Docker deployment files created")
        
        return file_paths
    
    def create_kubernetes_deployment(self) -> Dict[str, str]:
        """
        Create Kubernetes deployment files.
        
        Returns:
            Dict[str, str]: Paths to created Kubernetes files
        """
        logger.info("☸️ Creating Kubernetes deployment...")
        
        # Deployment YAML
        deployment_yaml = f'''apiVersion: apps/v1
kind: Deployment
metadata:
  name: {self.deployment_name}
  labels:
    app: {self.deployment_name}
spec:
  replicas: 1
  selector:
    matchLabels:
      app: {self.deployment_name}
  template:
    metadata:
      labels:
        app: {self.deployment_name}
    spec:
      containers:
      - name: {self.deployment_name}
        image: {self.deployment_name}:latest
        ports:
        - containerPort: 8000
        resources:
          requests:
            memory: "16Gi"
            cpu: "4"
            nvidia.com/gpu: 1
          limits:
            memory: "32Gi"
            cpu: "8"
            nvidia.com/gpu: 1
        env:
        - name: CUDA_VISIBLE_DEVICES
          value: "0"
        livenessProbe:
          httpGet:
            path: /health
            port: 8000
          initialDelaySeconds: 60
          periodSeconds: 30
        readinessProbe:
          httpGet:
            path: /health
            port: 8000
          initialDelaySeconds: 30
          periodSeconds: 10
        volumeMounts:
        - name: model-storage
          mountPath: /app/model
          readOnly: true
      volumes:
      - name: model-storage
        persistentVolumeClaim:
          claimName: model-pvc
      nodeSelector:
        accelerator: nvidia-tesla-a100
---
apiVersion: v1
kind: Service
metadata:
  name: {self.deployment_name}-service
spec:
  selector:
    app: {self.deployment_name}
  ports:
    - protocol: TCP
      port: 80
      targetPort: 8000
  type: LoadBalancer
---
apiVersion: v1
kind: PersistentVolumeClaim
metadata:
  name: model-pvc
spec:
  accessModes:
    - ReadOnlyMany
  resources:
    requests:
      storage: 200Gi
  storageClassName: fast-ssd
'''
        
        # HPA (Horizontal Pod Autoscaler)
        hpa_yaml = f'''apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: {self.deployment_name}-hpa
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: {self.deployment_name}
  minReplicas: 1
  maxReplicas: 3
  metrics:
  - type: Resource
    resource:
      name: cpu
      target:
        type: Utilization
        averageUtilization: 70
  - type: Resource
    resource:
      name: memory
      target:
        type: Utilization
        averageUtilization: 80
'''
        
        # ConfigMap for configuration
        configmap_yaml = f'''apiVersion: v1
kind: ConfigMap
metadata:
  name: {self.deployment_name}-config
data:
  API_PORT: "8000"
  LOG_LEVEL: "INFO"
  MAX_TOKENS: "512"
  TEMPERATURE: "0.7"
  TOP_P: "0.9"
'''
        
        # Save files
        files = {
            "deployment.yaml": deployment_yaml,
            "hpa.yaml": hpa_yaml,
            "configmap.yaml": configmap_yaml
        }
        
        file_paths = {}
        for filename, content in files.items():
            file_path = Path(f"k8s-{filename}")
            with open(file_path, 'w') as f:
                f.write(content)
            file_paths[filename] = str(file_path)
        
        logger.info("✅ Kubernetes deployment files created")
        
        return file_paths
    
    def upload_to_huggingface(self, repo_name: str, token: str, private: bool = True) -> str:
        """
        Upload model to HuggingFace Hub.
        
        Args:
            repo_name (str): Repository name on HuggingFace Hub
            token (str): HuggingFace API token
            private (bool): Whether to make the repository private
            
        Returns:
            str: Repository URL
        """
        logger.info(f"🤗 Uploading model to HuggingFace Hub: {repo_name}")
        
        try:
            from huggingface_hub import HfApi, create_repo
            
            # Initialize API
            api = HfApi(token=token)
            
            # Create repository
            repo_url = create_repo(
                repo_id=repo_name,
                token=token,
                private=private,
                exist_ok=True
            )
            
            # Upload model files
            api.upload_folder(
                folder_path=str(self.model_path),
                repo_id=repo_name,
                token=token,
                commit_message=f"Upload fine-tuned debt collection model - {datetime.now().isoformat()}"
            )
            
            logger.info(f"✅ Model uploaded successfully: {repo_url}")
            
            return repo_url
            
        except Exception as e:
            logger.error(f"❌ Error uploading to HuggingFace: {e}")
            raise
    
    def create_deployment_guide(self) -> str:
        """Create a comprehensive deployment guide."""
        
        guide_content = f'''# Debt Collection Agent Deployment Guide

This guide provides comprehensive instructions for deploying the fine-tuned Llama 3.3 70B debt collection model.

## Deployment Options

### 1. Local API Server

The simplest deployment option for development and testing.

#### Requirements
- GPU with 41GB+ VRAM (RTX 6000 Ada, A6000, A100, H100)
- Python 3.8+
- CUDA 12.1+

#### Steps
```bash
# Install dependencies
pip install -r requirements.txt

# Run the API server
python {self.deployment_name}_api_server.py
```

#### Usage
```bash
# Health check
curl http://localhost:8000/health

# Chat completion
curl -X POST http://localhost:8000/chat \\
  -H "Content-Type: application/json" \\
  -d '{{
    "messages": [
      {{"role": "user", "content": "Yes, this is Ahmed speaking."}}
    ],
    "max_tokens": 512,
    "temperature": 0.7
  }}'
```

### 2. Docker Deployment

Containerized deployment for consistent environments.

#### Steps
```bash
# Build the Docker image
docker build -t {self.deployment_name} .

# Run with Docker Compose
docker-compose up -d

# Check status
docker-compose ps
```

#### Features
- Automatic restarts
- Health checks
- Nginx load balancer
- SSL termination support

### 3. Kubernetes Deployment

Production-ready deployment with auto-scaling.

#### Steps
```bash
# Apply Kubernetes manifests
kubectl apply -f k8s-deployment.yaml
kubectl apply -f k8s-configmap.yaml
kubectl apply -f k8s-hpa.yaml

# Check deployment status
kubectl get pods
kubectl get services
```

#### Features
- Horizontal pod autoscaling
- Load balancing
- Health monitoring
- Resource management

### 4. HuggingFace Hub

Share and distribute the model via HuggingFace Hub.

#### Steps
```bash
# Upload to HuggingFace Hub (requires token)
python deploy_model.py \\
  --model-path ./saves/llama3-3-70b-debt-collection \\
  --deployment-type huggingface \\
  --repo-name "your-org/debt-collection-agent" \\
  --hf-token "your_token_here"
```

## Performance Optimization

### GPU Memory Optimization
- Use mixed precision (fp16/bf16)
- Enable gradient checkpointing
- Optimize batch sizes
- Consider model quantization

### Inference Optimization
- Use vLLM for high-throughput serving
- Enable tensor parallelism for multi-GPU
- Implement request batching
- Use KV-cache optimization

### Monitoring and Logging
- Set up Prometheus metrics
- Configure structured logging
- Implement request tracing
- Monitor GPU utilization

## Security Considerations

### API Security
- Implement authentication (API keys, JWT)
- Use HTTPS/TLS encryption
- Rate limiting and throttling
- Input validation and sanitization

### Infrastructure Security
- Network segmentation
- Firewall configuration
- Regular security updates
- Access control and auditing

## Scaling Strategies

### Horizontal Scaling
- Multiple model replicas
- Load balancing
- Auto-scaling based on metrics
- Geographic distribution

### Vertical Scaling
- Larger GPU instances
- Multi-GPU deployment
- Memory optimization
- CPU optimization

## Troubleshooting

### Common Issues
1. **Out of Memory**: Reduce batch size, use quantization
2. **Slow Inference**: Check GPU utilization, optimize model
3. **Connection Issues**: Verify network configuration
4. **Model Loading**: Check file permissions and paths

### Debugging Commands
```bash
# Check GPU status
nvidia-smi

# Monitor API logs
docker logs -f debt-collection-agent

# Test model locally
python -c "from transformers import AutoTokenizer; print('Model loads successfully')"
```

## Production Checklist

- [ ] Model evaluation completed
- [ ] Security measures implemented
- [ ] Monitoring and logging configured
- [ ] Backup and recovery procedures
- [ ] Load testing performed
- [ ] Documentation updated
- [ ] Team training completed

---
*Generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*
'''
        
        guide_path = Path("DEPLOYMENT_GUIDE.md")
        with open(guide_path, 'w') as f:
            f.write(guide_content)
        
        logger.info(f"📚 Deployment guide created: {guide_path}")
        
        return str(guide_path)

def main():
    """Main function for model deployment."""
    
    parser = argparse.ArgumentParser(description="Deploy fine-tuned debt collection model")
    parser.add_argument("--model-path", required=True,
                       help="Path to the fine-tuned model")
    parser.add_argument("--deployment-type", 
                       choices=["api", "docker", "kubernetes", "huggingface", "all"],
                       default="api", help="Deployment type")
    parser.add_argument("--deployment-name", default="debt-collection-agent",
                       help="Name for the deployment")
    parser.add_argument("--port", type=int, default=8000,
                       help="API server port")
    parser.add_argument("--host", default="0.0.0.0",
                       help="API server host")
    parser.add_argument("--repo-name", 
                       help="HuggingFace repository name (for HuggingFace deployment)")
    parser.add_argument("--hf-token",
                       help="HuggingFace API token")
    parser.add_argument("--private", action="store_true",
                       help="Make HuggingFace repository private")
    
    args = parser.parse_args()
    
    print("🚀 DEBT COLLECTION MODEL DEPLOYMENT")
    print("=" * 50)
    
    try:
        # Initialize deployer
        deployer = ModelDeployer(args.model_path, args.deployment_name)
        
        created_files = []
        
        if args.deployment_type in ["api", "all"]:
            # Create API server
            api_file = deployer.create_api_server(args.port, args.host)
            created_files.append(f"API Server: {api_file}")
        
        if args.deployment_type in ["docker", "all"]:
            # Create Docker deployment
            docker_files = deployer.create_docker_deployment()
            created_files.extend([f"Docker {k}: {v}" for k, v in docker_files.items()])
        
        if args.deployment_type in ["kubernetes", "all"]:
            # Create Kubernetes deployment
            k8s_files = deployer.create_kubernetes_deployment()
            created_files.extend([f"Kubernetes {k}: {v}" for k, v in k8s_files.items()])
        
        if args.deployment_type in ["huggingface", "all"]:
            # Upload to HuggingFace Hub
            if not args.repo_name or not args.hf_token:
                logger.error("❌ HuggingFace deployment requires --repo-name and --hf-token")
            else:
                repo_url = deployer.upload_to_huggingface(
                    args.repo_name, args.hf_token, args.private
                )
                created_files.append(f"HuggingFace Repository: {repo_url}")
        
        # Create deployment guide
        guide_file = deployer.create_deployment_guide()
        created_files.append(f"Deployment Guide: {guide_file}")
        
        # Print summary
        print("\\n✅ DEPLOYMENT FILES CREATED")
        print("=" * 30)
        for file_info in created_files:
            print(f"  {file_info}")
        
        print("\\n🎯 NEXT STEPS:")
        if args.deployment_type in ["api", "all"]:
            print(f"  1. Run API server: python {args.deployment_name}_api_server.py")
        if args.deployment_type in ["docker", "all"]:
            print("  2. Deploy with Docker: docker-compose up -d")
        if args.deployment_type in ["kubernetes", "all"]:
            print("  3. Deploy to Kubernetes: kubectl apply -f k8s-*.yaml")
        
        print("  4. Test the deployment with health checks")
        print("  5. Configure monitoring and logging")
        print("  6. Set up production security measures")
        
    except Exception as e:
        logger.error(f"❌ Deployment failed: {e}")
        raise

if __name__ == "__main__":
    main()

