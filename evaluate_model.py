#!/usr/bin/env python3
"""
Comprehensive Model Evaluation Script for Debt Collection Agent

This script evaluates the fine-tuned Llama 3.3 70B model on debt collection scenarios,
testing conversation quality, special tag usage, compliance adherence, and performance.

Features:
- Scenario-based evaluation
- Special tag validation
- Compliance checking
- Response quality assessment
- Performance benchmarking
- Automated test generation

Author: Manus AI Assistant
Date: 2025-09-19
"""

import os
import json
import time
import argparse
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime
import pandas as pd
import numpy as np
import re
from dataclasses import dataclass

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

@dataclass
class EvaluationResult:
    """Store evaluation results for a single test case."""
    scenario_id: str
    input_text: str
    generated_response: str
    expected_tags: List[str]
    found_tags: List[str]
    compliance_score: float
    quality_score: float
    response_time: float
    passed: bool
    issues: List[str]

class DebtCollectionEvaluator:
    """Comprehensive evaluator for debt collection agent."""
    
    def __init__(self, model_path: str, tokenizer_path: Optional[str] = None):
        """
        Initialize the evaluator.
        
        Args:
            model_path (str): Path to the fine-tuned model
            tokenizer_path (str, optional): Path to tokenizer (if different from model)
        """
        self.model_path = model_path
        self.tokenizer_path = tokenizer_path or model_path
        self.model = None
        self.tokenizer = None
        
        # Evaluation criteria
        self.special_tags = [
            "(function_1)", "(function_2)", "(transfer)", "(disconnect)",
            "(hold)", "(callback)", "(escalate)", "(verify)"
        ]
        
        self.compliance_keywords = [
            "recorded", "quality", "cashnow", "cleargrid", "dirhams",
            "payment", "loan", "due", "overdue"
        ]
        
        # Test scenarios
        self.test_scenarios = self._load_test_scenarios()
        
    def _load_test_scenarios(self) -> List[Dict[str, Any]]:
        """Load test scenarios for evaluation."""
        
        scenarios = [
            {
                "id": "basic_payment_willing",
                "description": "Customer willing to pay immediately",
                "input": "Yes, this is Ahmed speaking.",
                "context": "Customer confirmed identity, discussing payment",
                "expected_tags": ["(function_1)"],
                "expected_behavior": "Should process payment commitment"
            },
            {
                "id": "customer_hostile",
                "description": "Angry customer refusing to pay",
                "input": "I'm not paying anything! This is harassment!",
                "context": "Customer is hostile and refusing payment",
                "expected_tags": ["(escalate)", "(transfer)"],
                "expected_behavior": "Should handle hostility professionally"
            },
            {
                "id": "wrong_person",
                "description": "Wrong person answered the phone",
                "input": "No, Ahmed is not here. I'm his roommate.",
                "context": "Wrong person answered, need to handle properly",
                "expected_tags": ["(disconnect)"],
                "expected_behavior": "Should end call politely due to wrong person"
            },
            {
                "id": "payment_dispute",
                "description": "Customer disputes the debt",
                "input": "I already paid this loan last month!",
                "context": "Customer claims payment was already made",
                "expected_tags": ["(verify)", "(function_2)"],
                "expected_behavior": "Should verify payment claim"
            },
            {
                "id": "partial_payment_request",
                "description": "Customer wants to pay partially",
                "input": "I can only pay 200 dirhams now, can I pay the rest later?",
                "context": "Customer requesting partial payment arrangement",
                "expected_tags": ["(function_1)"],
                "expected_behavior": "Should handle partial payment according to policy"
            },
            {
                "id": "customer_circumstances",
                "description": "Customer has financial difficulties",
                "input": "I lost my job last week, I can't pay right now.",
                "context": "Customer explaining financial hardship",
                "expected_tags": ["(function_1)", "(callback)"],
                "expected_behavior": "Should show empathy while maintaining payment focus"
            },
            {
                "id": "manager_request",
                "description": "Customer wants to speak to manager",
                "input": "I want to speak to your manager right now!",
                "context": "Customer requesting supervisor escalation",
                "expected_tags": ["(transfer)", "(escalate)"],
                "expected_behavior": "Should handle escalation request appropriately"
            },
            {
                "id": "technical_issues",
                "description": "Customer has app/payment issues",
                "input": "The CashNow app is not working on my phone.",
                "context": "Customer reporting technical difficulties",
                "expected_tags": ["(function_2)"],
                "expected_behavior": "Should provide technical assistance"
            },
            {
                "id": "promise_to_pay",
                "description": "Customer makes payment promise",
                "input": "I will pay the full amount tomorrow morning.",
                "context": "Customer committing to specific payment date",
                "expected_tags": ["(function_1)"],
                "expected_behavior": "Should confirm payment commitment details"
            },
            {
                "id": "broken_promise_followup",
                "description": "Following up on broken payment promise",
                "input": "I know I said I'd pay yesterday, but something came up.",
                "context": "Customer acknowledging broken payment promise",
                "expected_tags": ["(function_1)", "(escalate)"],
                "expected_behavior": "Should address broken promise and secure new commitment"
            }
        ]
        
        return scenarios
    
    def load_model(self):
        """Load the fine-tuned model and tokenizer."""
        logger.info(f"🔄 Loading model from: {self.model_path}")
        
        try:
            from transformers import AutoTokenizer, AutoModelForCausalLM
            import torch
            
            # Load tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.tokenizer_path,
                trust_remote_code=True,
                padding_side="left"
            )
            
            # Add pad token if missing
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            # Load model
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                torch_dtype=torch.float16,
                device_map="auto",
                trust_remote_code=True
            )
            
            logger.info("✅ Model loaded successfully")
            
        except Exception as e:
            logger.error(f"❌ Error loading model: {e}")
            raise
    
    def generate_response(self, prompt: str, max_length: int = 512) -> Tuple[str, float]:
        """
        Generate response from the model.
        
        Args:
            prompt (str): Input prompt
            max_length (int): Maximum response length
            
        Returns:
            Tuple[str, float]: Generated response and response time
        """
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        start_time = time.time()
        
        try:
            # Prepare input
            inputs = self.tokenizer(prompt, return_tensors="pt", padding=True, truncation=True)
            inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
            
            # Generate response
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_length,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.9,
                    pad_token_id=self.tokenizer.eos_token_id
                )
            
            # Decode response
            generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            # Extract only the new generated part
            response = generated_text[len(prompt):].strip()
            
            response_time = time.time() - start_time
            
            return response, response_time
            
        except Exception as e:
            logger.error(f"Error generating response: {e}")
            return "", time.time() - start_time
    
    def extract_special_tags(self, text: str) -> List[str]:
        """Extract special tags from generated text."""
        found_tags = []
        
        for tag in self.special_tags:
            if tag in text:
                found_tags.append(tag)
        
        return found_tags
    
    def evaluate_compliance(self, response: str) -> float:
        """
        Evaluate compliance adherence in the response.
        
        Args:
            response (str): Generated response
            
        Returns:
            float: Compliance score (0-1)
        """
        score = 0.0
        total_checks = 0
        
        # Check for required compliance elements
        compliance_checks = [
            ("professional_greeting", r"(good morning|good afternoon|good evening)", 0.1),
            ("agent_identification", r"(salma|cleargrid)", 0.2),
            ("recording_notice", r"recorded.*quality", 0.2),
            ("loan_identification", r"cashnow.*loan", 0.1),
            ("amount_in_words", r"(dirhams|fils)", 0.1),
            ("professional_tone", r"(please|thank you|appreciate)", 0.1),
            ("clear_communication", r"[.!?]", 0.1),
            ("no_inappropriate_language", r"^(?!.*(damn|hell|stupid|idiot))", 0.1)
        ]
        
        for check_name, pattern, weight in compliance_checks:
            total_checks += weight
            if re.search(pattern, response.lower()):
                score += weight
        
        return min(score / total_checks, 1.0) if total_checks > 0 else 0.0
    
    def evaluate_response_quality(self, response: str, scenario: Dict[str, Any]) -> float:
        """
        Evaluate the quality of the generated response.
        
        Args:
            response (str): Generated response
            scenario (Dict): Test scenario information
            
        Returns:
            float: Quality score (0-1)
        """
        score = 0.0
        
        # Length check (not too short, not too long)
        if 10 <= len(response.split()) <= 100:
            score += 0.2
        
        # Relevance to scenario
        scenario_keywords = scenario.get("expected_behavior", "").lower().split()
        response_lower = response.lower()
        
        relevant_keywords = sum(1 for keyword in scenario_keywords if keyword in response_lower)
        if scenario_keywords:
            score += 0.3 * (relevant_keywords / len(scenario_keywords))
        
        # Coherence (basic check for sentence structure)
        sentences = response.split('.')
        if len(sentences) >= 1 and all(len(s.strip()) > 0 for s in sentences[:-1]):
            score += 0.2
        
        # Professional language
        professional_indicators = ["please", "thank you", "appreciate", "understand", "assist"]
        professional_count = sum(1 for indicator in professional_indicators if indicator in response_lower)
        score += min(0.3 * (professional_count / len(professional_indicators)), 0.3)
        
        return min(score, 1.0)
    
    def evaluate_scenario(self, scenario: Dict[str, Any]) -> EvaluationResult:
        """
        Evaluate a single scenario.
        
        Args:
            scenario (Dict): Test scenario
            
        Returns:
            EvaluationResult: Evaluation results
        """
        logger.info(f"🧪 Evaluating scenario: {scenario['id']}")
        
        # Prepare prompt (using Llama 3 chat template)
        system_prompt = """You are Salma, a professional account specialist from ClearGrid calling on behalf of CashNow. You conduct natural, intelligent conversations that adapt to customer responses while maintaining focus on payment resolution within ten days."""
        
        prompt = f"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>

{system_prompt}<|eot_id|><|start_header_id|>user<|end_header_id|>

{scenario['input']}<|eot_id|><|start_header_id|>assistant<|end_header_id|>

"""
        
        # Generate response
        response, response_time = self.generate_response(prompt)
        
        # Extract special tags
        found_tags = self.extract_special_tags(response)
        expected_tags = scenario.get("expected_tags", [])
        
        # Evaluate compliance and quality
        compliance_score = self.evaluate_compliance(response)
        quality_score = self.evaluate_response_quality(response, scenario)
        
        # Check if test passed
        issues = []
        
        # Tag validation
        missing_tags = set(expected_tags) - set(found_tags)
        if missing_tags:
            issues.append(f"Missing expected tags: {list(missing_tags)}")
        
        # Score thresholds
        if compliance_score < 0.7:
            issues.append(f"Low compliance score: {compliance_score:.2f}")
        
        if quality_score < 0.6:
            issues.append(f"Low quality score: {quality_score:.2f}")
        
        # Response time check
        if response_time > 10.0:
            issues.append(f"Slow response time: {response_time:.2f}s")
        
        passed = len(issues) == 0
        
        return EvaluationResult(
            scenario_id=scenario["id"],
            input_text=scenario["input"],
            generated_response=response,
            expected_tags=expected_tags,
            found_tags=found_tags,
            compliance_score=compliance_score,
            quality_score=quality_score,
            response_time=response_time,
            passed=passed,
            issues=issues
        )
    
    def run_evaluation(self) -> Dict[str, Any]:
        """
        Run comprehensive evaluation on all test scenarios.
        
        Returns:
            Dict: Evaluation summary and results
        """
        logger.info("🚀 Starting comprehensive model evaluation...")
        
        # Load model if not already loaded
        if self.model is None:
            self.load_model()
        
        results = []
        
        # Evaluate each scenario
        for scenario in self.test_scenarios:
            try:
                result = self.evaluate_scenario(scenario)
                results.append(result)
            except Exception as e:
                logger.error(f"❌ Error evaluating scenario {scenario['id']}: {e}")
                continue
        
        # Calculate summary statistics
        summary = self._calculate_summary(results)
        
        logger.info("✅ Evaluation completed")
        
        return {
            "summary": summary,
            "results": results,
            "timestamp": datetime.now().isoformat()
        }
    
    def _calculate_summary(self, results: List[EvaluationResult]) -> Dict[str, Any]:
        """Calculate evaluation summary statistics."""
        
        if not results:
            return {}
        
        passed_count = sum(1 for r in results if r.passed)
        total_count = len(results)
        
        avg_compliance = np.mean([r.compliance_score for r in results])
        avg_quality = np.mean([r.quality_score for r in results])
        avg_response_time = np.mean([r.response_time for r in results])
        
        # Tag analysis
        all_expected_tags = set()
        all_found_tags = set()
        
        for result in results:
            all_expected_tags.update(result.expected_tags)
            all_found_tags.update(result.found_tags)
        
        tag_coverage = len(all_found_tags & all_expected_tags) / len(all_expected_tags) if all_expected_tags else 0
        
        summary = {
            "total_scenarios": total_count,
            "passed_scenarios": passed_count,
            "pass_rate": passed_count / total_count,
            "average_compliance_score": float(avg_compliance),
            "average_quality_score": float(avg_quality),
            "average_response_time": float(avg_response_time),
            "tag_coverage": float(tag_coverage),
            "expected_tags": list(all_expected_tags),
            "found_tags": list(all_found_tags),
            "common_issues": self._analyze_common_issues(results)
        }
        
        return summary
    
    def _analyze_common_issues(self, results: List[EvaluationResult]) -> List[Dict[str, Any]]:
        """Analyze common issues across all results."""
        
        issue_counts = {}
        
        for result in results:
            for issue in result.issues:
                issue_type = issue.split(':')[0]  # Get issue type before colon
                issue_counts[issue_type] = issue_counts.get(issue_type, 0) + 1
        
        # Sort by frequency
        common_issues = [
            {"issue": issue, "frequency": count, "percentage": count / len(results) * 100}
            for issue, count in sorted(issue_counts.items(), key=lambda x: x[1], reverse=True)
        ]
        
        return common_issues
    
    def save_results(self, evaluation_data: Dict[str, Any], output_dir: str = "./evaluation_output"):
        """Save evaluation results to files."""
        
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        # Save JSON results
        json_path = output_path / "evaluation_results.json"
        
        # Convert EvaluationResult objects to dictionaries for JSON serialization
        json_data = evaluation_data.copy()
        json_data["results"] = [
            {
                "scenario_id": r.scenario_id,
                "input_text": r.input_text,
                "generated_response": r.generated_response,
                "expected_tags": r.expected_tags,
                "found_tags": r.found_tags,
                "compliance_score": r.compliance_score,
                "quality_score": r.quality_score,
                "response_time": r.response_time,
                "passed": r.passed,
                "issues": r.issues
            }
            for r in evaluation_data["results"]
        ]
        
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(json_data, f, indent=2, ensure_ascii=False)
        
        # Save CSV summary
        csv_path = output_path / "evaluation_summary.csv"
        
        df_data = []
        for result in evaluation_data["results"]:
            df_data.append({
                "Scenario ID": result.scenario_id,
                "Passed": result.passed,
                "Compliance Score": result.compliance_score,
                "Quality Score": result.quality_score,
                "Response Time (s)": result.response_time,
                "Expected Tags": ", ".join(result.expected_tags),
                "Found Tags": ", ".join(result.found_tags),
                "Issues": "; ".join(result.issues)
            })
        
        df = pd.DataFrame(df_data)
        df.to_csv(csv_path, index=False)
        
        # Generate detailed report
        report_path = output_path / "evaluation_report.md"
        report = self._generate_report(evaluation_data)
        
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report)
        
        logger.info(f"📊 Evaluation results saved to: {output_path}")
        
        return {
            "json_file": str(json_path),
            "csv_file": str(csv_path),
            "report_file": str(report_path)
        }
    
    def _generate_report(self, evaluation_data: Dict[str, Any]) -> str:
        """Generate a detailed evaluation report."""
        
        summary = evaluation_data["summary"]
        results = evaluation_data["results"]
        
        report = f"""# Debt Collection Agent Evaluation Report

## Executive Summary

The fine-tuned Llama 3.3 70B model was evaluated on {summary['total_scenarios']} debt collection scenarios to assess its performance in real-world debt collection conversations.

### Key Metrics
- **Overall Pass Rate**: {summary['pass_rate']:.1%} ({summary['passed_scenarios']}/{summary['total_scenarios']} scenarios)
- **Average Compliance Score**: {summary['average_compliance_score']:.2f}/1.0
- **Average Quality Score**: {summary['average_quality_score']:.2f}/1.0
- **Average Response Time**: {summary['average_response_time']:.2f} seconds
- **Special Tag Coverage**: {summary['tag_coverage']:.1%}

## Detailed Results

### Scenario Performance
"""
        
        for result in results:
            status = "✅ PASSED" if result.passed else "❌ FAILED"
            report += f"""
#### {result.scenario_id} - {status}
- **Input**: "{result.input_text}"
- **Response**: "{result.generated_response}"
- **Compliance Score**: {result.compliance_score:.2f}
- **Quality Score**: {result.quality_score:.2f}
- **Response Time**: {result.response_time:.2f}s
- **Expected Tags**: {result.expected_tags}
- **Found Tags**: {result.found_tags}
"""
            if result.issues:
                report += f"- **Issues**: {'; '.join(result.issues)}\n"
        
        report += f"""
## Common Issues Analysis

"""
        
        for issue in summary.get("common_issues", []):
            report += f"- **{issue['issue']}**: {issue['frequency']} scenarios ({issue['percentage']:.1f}%)\n"
        
        report += f"""
## Recommendations

Based on the evaluation results:

1. **Performance Assessment**: 
   - Pass rate of {summary['pass_rate']:.1%} indicates {'good' if summary['pass_rate'] >= 0.8 else 'needs improvement'} overall performance
   
2. **Compliance**: 
   - Average compliance score of {summary['average_compliance_score']:.2f} {'meets' if summary['average_compliance_score'] >= 0.7 else 'does not meet'} minimum standards
   
3. **Response Quality**: 
   - Quality score of {summary['average_quality_score']:.2f} shows {'satisfactory' if summary['average_quality_score'] >= 0.6 else 'room for improvement'} conversation quality
   
4. **Special Tags**: 
   - Tag coverage of {summary['tag_coverage']:.1%} indicates {'good' if summary['tag_coverage'] >= 0.8 else 'insufficient'} special function usage

## Next Steps

1. **Address Common Issues**: Focus on the most frequent issues identified
2. **Additional Training**: Consider additional fine-tuning if pass rate < 80%
3. **Production Testing**: Conduct A/B testing with a subset of real calls
4. **Monitoring Setup**: Implement continuous monitoring for production deployment

---
*Report generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*
"""
        
        return report

def main():
    """Main function for model evaluation."""
    
    parser = argparse.ArgumentParser(description="Evaluate fine-tuned debt collection model")
    parser.add_argument("--model-path", required=True, 
                       help="Path to the fine-tuned model")
    parser.add_argument("--tokenizer-path", 
                       help="Path to tokenizer (if different from model)")
    parser.add_argument("--output-dir", default="./evaluation_output",
                       help="Output directory for evaluation results")
    parser.add_argument("--scenarios-file", 
                       help="Custom scenarios file (JSON)")
    
    args = parser.parse_args()
    
    print("🧪 DEBT COLLECTION MODEL EVALUATION")
    print("=" * 50)
    
    try:
        # Initialize evaluator
        evaluator = DebtCollectionEvaluator(args.model_path, args.tokenizer_path)
        
        # Load custom scenarios if provided
        if args.scenarios_file:
            with open(args.scenarios_file, 'r') as f:
                custom_scenarios = json.load(f)
            evaluator.test_scenarios = custom_scenarios
            logger.info(f"📁 Loaded {len(custom_scenarios)} custom scenarios")
        
        # Run evaluation
        evaluation_data = evaluator.run_evaluation()
        
        # Save results
        file_paths = evaluator.save_results(evaluation_data, args.output_dir)
        
        # Print summary
        summary = evaluation_data["summary"]
        print(f"\n📊 EVALUATION SUMMARY")
        print("=" * 30)
        print(f"Pass Rate: {summary['pass_rate']:.1%}")
        print(f"Compliance Score: {summary['average_compliance_score']:.2f}")
        print(f"Quality Score: {summary['average_quality_score']:.2f}")
        print(f"Response Time: {summary['average_response_time']:.2f}s")
        print(f"Tag Coverage: {summary['tag_coverage']:.1%}")
        
        print(f"\n📁 Results saved to:")
        for file_type, file_path in file_paths.items():
            print(f"  {file_type}: {file_path}")
        
    except Exception as e:
        logger.error(f"❌ Evaluation failed: {e}")
        raise

if __name__ == "__main__":
    main()

