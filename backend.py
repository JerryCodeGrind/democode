#!/usr/bin/env python3
"""
Simplified AI Doctor Backend - With Hardcoded Progression
Progression: Initial question → Question 1 → Question 2 → Vitals → Question 3 → Question 4 → Question 5 → Temperature → Complete
"""

import json
import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from flask import Flask, request, jsonify
from flask_socketio import SocketIO, emit
import threading
import argparse
import socket
import time
import multiprocessing
import shutil
import re

# Add these after your imports and before the model configuration
DERMATOSCOPE_PROMPT = """
You are a dermatology assistant trained in polarized dermoscopy interpretation. Analyze this polarized dermatoscopic image and provide a structured diagnostic summary.
Please provide:
1. GENERAL OVERVIEW
- Description of the lesion or area visualized
- Anatomical location if discernible
2. DERMATOSCOPIC FEATURES
- Pigment network, vascular patterns, streaks, dots, globules
- Presence of structures like milia-like cysts, comedo-like openings, blue-white veil, crystalline structures
- Color patterns (e.g., brown, black, red, blue, white, yellow)
- Symmetry and border definition
3. CLINICAL INTERPRETATION
- Differential diagnosis based on dermoscopic criteria
- Recommendation for biopsy, follow-up, or no action
- Urgency level (e.g., routine, expedited, immediate)
Keep the response concise and medically relevant.
"""

OTOSCOPE_PROMPT = """
You are a medical assistant trained in otoscopic examination interpretation. Analyze this otoscopic image and provide a structured diagnostic summary.
Please provide:
1. GENERAL OVERVIEW
- Description of the ear anatomy or area visualized
- Side (left/right) if discernible
2. OTOSCOPIC FEATURES
- Condition of the external auditory canal (e.g., cerumen, swelling, discharge)
- Visualization of the tympanic membrane (color, translucency, position, perforations)
- Presence of fluid, inflammation, scarring, or foreign bodies
- Vascular patterns or other notable structures
3. CLINICAL INTERPRETATION
- Differential diagnosis based on otoscopic criteria
- Recommendation for follow-up, treatment, or referral
- Urgency level (e.g., routine, expedited, immediate)
Keep the response concise and medically relevant.
"""

GENERAL_MEDICAL_PROMPT = """You are a medical assistant specialized in clinical visual examination. Analyze this medical image and provide a structured report.

Please provide:

1. GENERAL DESCRIPTION
- What you observe in the image
- Body area/location if identifiable

2. VISUAL FINDINGS
- Shape, size, color, borders
- Surface texture and characteristics
- Number and distribution of any abnormalities

3. CLINICAL ASSESSMENT
- Potential conditions or findings
- Recommendations for further evaluation
- Any urgent concerns

Keep the response concise and medically relevant."""

# ============================================================================
# LOCAL MODEL CONFIGURATION 
# ============================================================================
MODEL_PATH = "CodCodingCode/qwen3b-medV2.5"  # HuggingFace model path
HF_TOKEN = "hf token"  # Your HuggingFace token

from openai import OpenAI

# Initialize OpenAI client (only for patient vignette summarization)
client = OpenAI(
    api_key="replace with openai api key"
)
model = "gpt-4o-mini"

app = Flask(__name__)
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')

# ============================================================================
# PATIENT DATA STRUCTURE - WITH SEPARATED DATA TYPES
# ============================================================================
patient_data = {
    "vitals": None,  # HR, SpO2, RR only
    "temperature": None,  # Separate temperature data
    "vision_analysis": None,  # Claude analysis results from Pi
    "formatted_clinical_data": ""
}

# HARDCODED PROGRESSION STATE
# NEW Progression: Demographics → Chief Complaint → Question 1 → Question 2 → Vitals → Question 3 → Question 4 → Question 5 → Temperature → Complete
progression_steps = [
    "demographics",       # Step 0: "Please tell me your name, age, and gender"
    "chief_complaint",    # Step 1: "What brings you in today?"
    "question_1",         # Step 2: First follow-up question
    "question_2",         # Step 3: Second follow-up question
    "vitals",             # Step 4: Collect vital signs
    "question_3",         # Step 5: Third follow-up question
    "question_4",         # Step 6: Fourth follow-up question
    "question_5",         # Step 7: Fifth follow-up question
    "temperature",        # Step 8: Collect temperature  
    "complete"            # Step 9: Generate summary and complete
]

conversation_state = {
    "current_step": 0,  # Index into progression_steps
    "conversation_history": [],
    "waiting_for_input": False,
    "demographics": "",  # Store demographic information
    "chief_complaint": "",
    "accumulated_vignette": "",
    "vitals_collected": False,
    "temperature_collected": False,
    "vision_collected": False
}

# Store connected Raspberry Pi clients
connected_pis = {}

# Global model client
model_client = None

# ============================================================================
# ORIGINAL LOCAL MODEL CODE (same as before but condensed)
# ============================================================================
def format_qwen_prompt(instruction, input_text):
    """Format prompt using Qwen2.5 ChatML format"""
    return (
        f"<|im_start|>system\n{instruction}<|im_end|>\n"
        f"<|im_start|>user\n"
        f"Input: {input_text}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )

class LocalModelInference:
    def __init__(self, model_path, device="auto"):
        self.model_path = model_path
        
        # AGGRESSIVE GPU FORCING
        print(f"🔍 CUDA Available: {torch.cuda.is_available()}")
        print(f"🔍 CUDA Device Count: {torch.cuda.device_count()}")
        
        if torch.cuda.is_available():
            # Set CUDA device explicitly
            torch.cuda.set_device(0)
            self.device = torch.device("cuda:0")
            print(f"🔧 FORCED GPU device: {self.device}")
            print(f"🔧 Current CUDA device: {torch.cuda.current_device()}")
            
            # Clear any existing GPU memory
            torch.cuda.empty_cache()
            print("🧹 Cleared GPU cache before loading")
        else:
            self.device = torch.device("cpu")
            print("❌ No GPU available, falling back to CPU")
            raise RuntimeError("GPU not available but required for fast inference!")

        print(f"🔄 Loading model from {model_path}...")

        # Load tokenizer with fast option
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, 
            token=HF_TOKEN, 
            use_fast=True,  # Use Rust-based fast tokenizer
            trust_remote_code=True
        )

        # Ensure pad token is set
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            print("🔧 Set pad_token to eos_token")

        # MULTIPLE GPU FORCING STRATEGIES
        print("🔄 Attempting GPU model loading with multiple strategies...")
        
        # Strategy 1: Direct device specification
        try:
            print("📋 Strategy 1: Direct GPU device map")
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path,
                token=HF_TOKEN,
                device_map={"": "cuda:0"},  # Force ALL layers on GPU 0
                torch_dtype=torch.float16,  # Changed from bfloat16
                trust_remote_code=True,
                low_cpu_mem_usage=True,
            )
            print("✅ Strategy 1 successful!")
            
        except Exception as e:
            print(f"❌ Strategy 1 failed: {e}")
            
            # Strategy 2: Auto with GPU preference
            try:
                print("📋 Strategy 2: Auto device map with GPU preference")
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_path,
                    token=HF_TOKEN,
                    device_map="cuda:0",  # Single GPU specification
                    torch_dtype=torch.float16,
                    trust_remote_code=True,
                    low_cpu_mem_usage=True,
                )
                print("✅ Strategy 2 successful!")
                
            except Exception as e2:
                print(f"❌ Strategy 2 failed: {e2}")
                
                # Strategy 3: Load then move to GPU
                try:
                    print("📋 Strategy 3: Load then manually move to GPU")
                    self.model = AutoModelForCausalLM.from_pretrained(
                        model_path,
                        token=HF_TOKEN,
                        torch_dtype=torch.float16,
                        trust_remote_code=True,
                        low_cpu_mem_usage=True,
                    )
                    # Manually move to GPU
                    print("🔄 Manually moving model to GPU...")
                    self.model = self.model.to(self.device)
                    print("✅ Strategy 3 successful!")
                    
                except Exception as e3:
                    print(f"❌ All GPU strategies failed: {e3}")
                    raise RuntimeError("Cannot load model on GPU!")

        # Set model to evaluation mode
        self.model.eval()

        # COMPREHENSIVE GPU VERIFICATION
        print("🔍" + "="*60)
        print("🔍 COMPREHENSIVE GPU VERIFICATION")
        print("🔍" + "="*60)
        
        # Check all model parameters
        gpu_params = 0
        cpu_params = 0
        total_params = 0
        
        for name, param in self.model.named_parameters():
            total_params += 1
            if 'cuda' in str(param.device):
                gpu_params += 1
            else:
                cpu_params += 1
            
            # Print first few parameter locations
            if total_params <= 5:
                print(f"🔧 Parameter {name}: {param.device}")
        
        print(f"📊 Parameter Distribution:")
        print(f"   • GPU Parameters: {gpu_params}")
        print(f"   • CPU Parameters: {cpu_params}")
        print(f"   • Total Parameters: {total_params}")
        
        # Check model device
        try:
            model_device = next(self.model.parameters()).device
            print(f"🎯 Model Primary Device: {model_device}")
        except:
            print("❌ Could not determine model device")
        
        # Check GPU memory usage
        if torch.cuda.is_available():
            memory_allocated = torch.cuda.memory_allocated(0) / 1e9
            memory_reserved = torch.cuda.memory_reserved(0) / 1e9
            memory_total = torch.cuda.get_device_properties(0).total_memory / 1e9
            
            print(f"💾 GPU Memory Status:")
            print(f"   • Allocated: {memory_allocated:.2f}GB")
            print(f"   • Reserved: {memory_reserved:.2f}GB") 
            print(f"   • Total Available: {memory_total:.1f}GB")
            print(f"   • GPU Utilization: {(memory_allocated/memory_total)*100:.1f}%")
            
            if memory_allocated < 1.0:
                print("❌ WARNING: Very low GPU memory usage - model might be on CPU!")
            else:
                print("✅ Good GPU memory usage - model appears to be on GPU")
        
        print("🔍" + "="*60)
        print(f"✅ Model loaded successfully!")
        print(f"📊 Model device map: {getattr(self.model, 'hf_device_map', 'N/A')}")
        print(f"🔧 Tokenizer vocab size: {len(self.tokenizer)}")

    def generate(self, prompt, max_new_tokens=800):
        """Generate text using the local model with Qwen formatting"""
        try:
            # Tokenize input
            inputs = self.tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=2048,  # Adjust based on your model's context length
                padding=False,
            )

            # Move inputs to the same device as model
            if hasattr(self.model, "device"):
                device = self.model.device
            else:
                device = next(self.model.parameters()).device

            inputs = {k: v.to(device) for k, v in inputs.items()}

            # Generate
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    temperature=0.2,
                    do_sample=True,
                    repetition_penalty=1.1,
                    no_repeat_ngram_size=3,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    early_stopping=False,
                )

            # Decode the generated text
            generated_text = self.tokenizer.decode(
                outputs[0], skip_special_tokens=False
            )

            # Remove the input prompt from the generated text
            response = generated_text[len(prompt) :].strip()

            # Clean up Qwen special tokens from the response
            response = response.replace("<|im_end|>", "").strip()

            return response

        except Exception as e:
            print(f"❌ Generation failed: {e}")
            raise

    def clear_cache(self):
        """Clear GPU cache to free memory"""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def get_model_info(self):
        """Get information about the local model"""
        return {
            "model_path": self.model_path,
            "device": str(self.device),
            "type": "Local HuggingFace Model",
            "tokenizer_vocab_size": len(self.tokenizer) if hasattr(self, 'tokenizer') else 'N/A'
        }

def save_conversation_state(conversation_log, filename="clinical_conversation_log.json"):
    """Save current conversation state to JSON file after each turn"""
    try:
        with open(filename, "w") as f:
            json.dump(conversation_log, f, indent=2)
        print(f"💾 Conversation state saved to {filename}")
    except Exception as e:
        print(f"❌ Error saving conversation state: {e}")

# Simple conversation log without timestamps
conversation_log = {"iterations": []}

def extract_thinking_and_answer(raw_output):
    """Extract THINKING and ANSWER sections from raw output"""
    thinking = ""
    answer = ""

    if "THINKING:" in raw_output and "ANSWER:" in raw_output:
        # Both sections present
        thinking_start = raw_output.find("THINKING:") + len("THINKING:")
        answer_start = raw_output.find("ANSWER:") + len("ANSWER:")

        thinking = raw_output[thinking_start : raw_output.find("ANSWER:")].strip()
        answer = raw_output[answer_start:].strip()

        # Clean up common artifacts
        answer = answer.replace("STOP HERE", "").replace("Do not add", "").strip()

    elif "THINKING:" in raw_output:
        # Only thinking section
        thinking_start = raw_output.find("THINKING:") + len("THINKING:")
        thinking = raw_output[thinking_start:].strip()
        answer = ""

    elif "ANSWER:" in raw_output:
        # Only answer section
        answer_start = raw_output.find("ANSWER:") + len("ANSWER:")
        answer = raw_output[answer_start:].strip()
        answer = answer.replace("STOP HERE", "").replace("Do not add", "").strip()
        thinking = ""

    else:
        # Neither section, treat entire output as answer
        answer = raw_output.strip()
        thinking = ""

    return thinking, answer

def clean_doctor_question(raw_question):
    """Clean and extract just the question from doctor output"""

    # Remove common prefixes and artifacts
    cleaned = raw_question.strip()

    # Remove THINKING/ANSWER artifacts
    cleaned = cleaned.replace("THINKING:", "").replace("ANSWER:", "")

    # Remove instructions and meta-text
    lines = cleaned.split("\n")
    question_lines = []

    for line in lines:
        line = line.strip()
        # Skip meta-commentary lines
        if any(
            skip_phrase in line.lower()
            for skip_phrase in [
                "this question is different",
                "therefore, asking about",
                "specifically, knowing what",
                "additionally, vital sign",
                "whereas now i want",
                "the vignette indicates",
                "since her symptoms",
                "understanding her physical",
                "based on the patient",
                "given the current",
                "to better understand",
            ]
        ):
            continue

        # Look for actual questions
        if "?" in line and len(line) > 10:
            question_lines.append(line)

    if question_lines:
        # Return the first clean question found
        return question_lines[0].strip()

    # Fallback: look for question patterns in the original text
    sentences = cleaned.split(".")
    for sentence in sentences:
        sentence = sentence.strip()
        if "?" in sentence and len(sentence) > 10:
            return sentence.strip() + ("?" if not sentence.endswith("?") else "")

    # Last resort: return first reasonable length sentence that sounds like a question
    sentences = cleaned.split(".")
    for sentence in sentences:
        sentence = sentence.strip()
        if 10 < len(sentence) < 150 and any(
            q_word in sentence.lower()
            for q_word in [
                "what",
                "when",
                "where",
                "how",
                "why",
                "can you",
                "have you",
                "do you",
                "did you",
            ]
        ):
            return sentence.strip() + "?"

    # Final fallback
    return "Can you tell me more about your symptoms?"

# ============================================================================
# ENHANCED CLINICAL DATA FORMATTING WITH ALL DATA TYPES
# ============================================================================
def format_clinical_data():
    """Format all accumulated clinical data"""
    clinical_context = []
    
    # Vitals Data (HR, SpO2, RR, BP)
    if patient_data["vitals"]:
        vitals = patient_data["vitals"]
        hr = vitals.get('heart_rate')
        spo2 = vitals.get('spo2')
        rr = vitals.get('respiratory_rate')
        sbp = vitals.get('systolic_bp')  
        dbp = vitals.get('diastolic_bp')  
        
        vitals_parts = []
        if hr:
            vitals_parts.append(f"Heart Rate {hr} BPM")
        if spo2:
            vitals_parts.append(f"SpO2 {spo2}%")
        if rr:
            vitals_parts.append(f"Respiratory Rate {rr} breaths/min")
        if sbp and dbp: 
            vitals_parts.append(f"Blood Pressure {sbp}/{dbp} mmHg")
        
        if vitals_parts:
            vitals_str = "VITAL SIGNS: " + ", ".join(vitals_parts)
            clinical_context.append(vitals_str)
    
    # Temperature Data (separate)
    if patient_data["temperature"]:
        temp = patient_data["temperature"].get('temperature')
        if temp:
            temp_str = f"BODY TEMPERATURE: {temp}°F"
            clinical_context.append(temp_str)
    
    # Vision Analysis (Claude results from Pi)
    if patient_data["vision_analysis"]:
        vision_text = patient_data["vision_analysis"]
        if isinstance(vision_text, dict):
            vision_text = vision_text.get("analysis", str(vision_text))
        vision_str = f"VISUAL ASSESSMENT: {vision_text}"
        clinical_context.append(vision_str)
    
    # Update formatted data
    patient_data["formatted_clinical_data"] = " | ".join(clinical_context) if clinical_context else ""
    return patient_data["formatted_clinical_data"]

def summarizer_prompt(conversation):
    """Summarizer prompt with clinical data"""
    clinical_data = format_clinical_data()
    
    return f"""You are generating training data for a clinical summarizer reasoning model.

Your task is to generate a VIGNETTE SUMMARY by adding the information from the latest conversation turn.

ACCUMULATED CLINICAL DATA: {clinical_data}

FULL CONVERSATION CONTEXT (for reference only): {json.dumps(conversation)}

YOU MUST RESPOND IN THE FOLLOWING FORMAT:

Chief Complaint: [PRESERVE existing + add any new chief complaint details]
Demographics: [PRESERVE existing + add demographics from patient conversation]

History of Present Illness: [PRESERVE existing timeline and symptoms + ADD new symptoms/timeline details from latest conversation]
Associated Symptoms: [PRESERVE existing + ADD new symptoms mentioned in latest conversation]
Pertinent Negatives: [PRESERVE existing + ADD new negatives from latest conversation]
Objective Findings: [Include all clinical data: {clinical_data}]
Missing Information: [UPDATE by removing answered items and adding newly identified gaps]"""

def generate_patient_vignette():
    """Generate patient vignette using ALL collected information"""
    print("📋 Generating patient vignette with all collected data...")
    
    # Use summarizer prompt
    prompt = summarizer_prompt(conversation_state["conversation_history"])
    
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You are a clinical summarizer assistant."},
                {"role": "user", "content": prompt},
            ],
            max_tokens=1000,
            temperature=0.1,
        )
        vignette = response.choices[0].message.content
    except Exception as e:
        print(f"❌ GPT API error: {e}")
        # Fallback vignette
        clinical_data = format_clinical_data()
        conversation_text = "\n".join(conversation_state["conversation_history"])
        vignette = f"Chief Complaint: {conversation_state['chief_complaint']}\nClinical Data: {clinical_data}\nConversation Summary: {conversation_text}"
    
    conversation_state["accumulated_vignette"] = vignette
    print(f"📋 Generated Vignette:\n{vignette}")
    return vignette

def run_clinical_iteration():
    """Run clinical iteration using LOCAL MODEL for both diagnoser and questioner"""
    print(f"🔄 Running Clinical Iteration for Step {conversation_state['current_step']} (LOCAL MODEL)")
    
    # Clear GPU cache periodically
    if conversation_state['current_step'] % 2 == 0:
        model_client.clear_cache()
    
    # Get current vignette
    vignette = conversation_state["accumulated_vignette"]
    
    # DEBUG: Print input vignette
    print("📋" + "="*80)
    print("📋 INPUT VIGNETTE:")
    print("📋" + "="*80)
    print(f"{vignette}")
    print("📋" + "="*80)
    
    # Diagnostic Reasoning using LOCAL MODEL with FORCED THINKING/ANSWER format
    stage = "Early Stage" if conversation_state["current_step"] < 5 else "Middle Stage" if conversation_state["current_step"] < 8 else "Late Stage"
    if stage == "Early Stage":
        instruction2 = """You are a diagnostic reasoning model (Early Stage). Based on the patient vignette and early-stage observations, generate a list of plausible diagnoses with reasoning. Focus on broad differentials, considering common and uncommon conditions.

You MUST respond in this EXACT format:

THINKING:
[Your detailed reasoning process about the patient's symptoms, what you're considering, differential diagnoses, etc.]

ANSWER:
[Your final list of 3-5 possible diagnoses with brief explanations]"""
    elif stage == "Middle Stage":
        instruction2 = """You are a diagnostic reasoning model (Middle Stage). Based on the patient vignette and gathered information, refine the differential diagnoses. Focus on narrowing down possibilities while considering additional data collected.

You MUST respond in this EXACT format:

THINKING:
[Your detailed reasoning process about how new information changes your assessment, what diagnoses you're ruling in/out, etc.]

ANSWER:
[Your refined list of 2-4 most likely diagnoses with detailed reasoning]"""
    else:
        instruction2 = """You are a diagnostic reasoning model (Late Stage). Based on the comprehensive patient vignette and narrowed differentials from previous dialogue, generate a focused list of the most likely diagnoses with detailed reasoning.

You MUST respond in this EXACT format:

THINKING:
[Your detailed reasoning process about the complete clinical picture, how all information fits together, etc.]

ANSWER:
[Your final 1-3 most likely diagnoses with comprehensive reasoning]"""
    
    prompt2 = format_qwen_prompt(instruction2, vignette)
    
    # DEBUG: Print diagnostic prompt
    print("🔍" + "="*80)
    print("🔍 DIAGNOSTIC PROMPT SENT TO MODEL:")
    print("🔍" + "="*80)
    print(f"INSTRUCTION: {instruction2}")
    print(f"INPUT: {vignette}")
    print("🔍" + "="*80)
    
    print("🔄 Generating diagnostic reasoning (LOCAL MODEL)...")
    raw_output = model_client.generate(prompt2, max_new_tokens=600)  # Increased for THINKING section
    
    # DEBUG: Print raw diagnostic output
    print("🔬" + "="*80)
    print("🔬 RAW DIAGNOSTIC OUTPUT FROM MODEL:")
    print("🔬" + "="*80)
    print(f"{raw_output}")
    print("🔬" + "="*80)
    
    thinking2, answer2 = extract_thinking_and_answer(raw_output)
    
    diagnostic_reasoning = answer2 if answer2 else raw_output
    
    # PRINT FULL DIAGNOSTIC REASONING TO TERMINAL
    print("🩺" + "="*80)
    print("🩺 FULL DIAGNOSTIC REASONING OUTPUT:")
    print("🩺" + "="*80)
    if thinking2:
        print(f"💭 THINKING SECTION:\n{thinking2}")
        print("🩺" + "-"*80)
    print(f"📝 DIAGNOSTIC REASONING:\n{diagnostic_reasoning}")
    print("🩺" + "="*80)
    
    # Question Generation using LOCAL MODEL with FORCED THINKING/ANSWER format
    stage_q = "Early Stage" if conversation_state["current_step"] < 5 else "Late Stage"
    instruction3 = f"""You are a questioning agent ({stage_q}). Your task is to propose highly relevant {stage_q.lower()} questions that can open the differential diagnosis widely. Consider the patient's current presentation. Use epidemiology, demographics, and vague presenting symptoms as guides.

You MUST respond in this EXACT format:

THINKING:
[Your reasoning about what information is missing, what questions would be most helpful for diagnosis, why this specific question is important, etc.]

ANSWER:
[Your single, specific follow-up question - just the question, nothing else]"""

    input3 = f"VIGNETTE: {vignette}\nDIAGNOSIS: {diagnostic_reasoning}\nPREVIOUS Questions: {conversation_state['conversation_history'][-4:]}\nConversation History: {conversation_state['conversation_history']}"
    prompt3 = format_qwen_prompt(instruction3, input3)
    
    # DEBUG: Print question prompt
    print("🔍" + "="*80)
    print("🔍 QUESTION PROMPT SENT TO MODEL:")
    print("🔍" + "="*80)
    print(f"INSTRUCTION: {instruction3}")
    print(f"INPUT: {input3}")
    print("🔍" + "="*80)
    
    print("🔄 Generating question (LOCAL MODEL)...")
    raw_output3 = model_client.generate(prompt3, max_new_tokens=400)  # Increased for THINKING section
    
    # DEBUG: Print raw question output
    print("🔬" + "="*80)
    print("🔬 RAW QUESTION OUTPUT FROM MODEL:")
    print("🔬" + "="*80)
    print(f"{raw_output3}")
    print("🔬" + "="*80)
    
    thinking3, answer3 = extract_thinking_and_answer(raw_output3)
    
    # PRINT FULL QUESTION GENERATION TO TERMINAL
    print("❓" + "="*80)
    print("❓ FULL QUESTION GENERATION OUTPUT:")
    print("❓" + "="*80)
    if thinking3:
        print(f"💭 THINKING SECTION:\n{thinking3}")
        print("❓" + "-"*80)
    print(f"📝 RAW QUESTION OUTPUT:\n{answer3 if answer3 else raw_output3}")
    print("❓" + "-"*80)
    
    # Clean the question
    question = clean_doctor_question(answer3 if answer3 else raw_output3)
    
    print(f"✨ CLEANED FINAL QUESTION: {question}")
    print("❓" + "="*80)
    
    # Save iteration data
    iteration_data = {
        "step": conversation_state["current_step"],
        "progression_step": progression_steps[conversation_state["current_step"]],
        "vignette": vignette,
        "diagnostic_reasoning": {
            "instruction": instruction2,
            "input": vignette,
            "raw_output": raw_output,
            "thinking": thinking2,
            "answer": diagnostic_reasoning,
            "stage": stage
        },
        "question_generation": {
            "instruction": instruction3,
            "input": input3,
            "raw_output": raw_output3,
            "thinking": thinking3,
            "answer": answer3,
            "stage": stage_q,
            "extracted_question": question
        },
        "clinical_data": format_clinical_data()
    }
    
    conversation_log["iterations"].append(iteration_data)
    save_conversation_state(conversation_log)
    
    return question

def send_to_pi(message, message_type="doctor_question", extra_data=None):
    """Send message to connected Raspberry Pi via WebSocket"""
    if connected_pis:
        data = {
            'type': message_type,
            'message': message
        }
        if extra_data:
            data.update(extra_data)
        
        socketio.emit('doctor_message', data)
        print(f"📤 Sent to Pi ({message_type}): {message[:100]}...")
    else:
        print("⚠️ No Raspberry Pi connected to receive message")

def get_current_step_name():
    """Get current step name from progression"""
    if conversation_state["current_step"] < len(progression_steps):
        return progression_steps[conversation_state["current_step"]]
    return "complete"

def process_hardcoded_step():
    """Process the current step in hardcoded progression"""
    current_step_name = get_current_step_name()
    
    print(f"\n🔄 Processing Step {conversation_state['current_step']}: {current_step_name}")
    
    # Generate vignette first (except for initial question)
    if conversation_state["current_step"] > 0:
        vignette = generate_patient_vignette()
    
    if current_step_name == "demographics":
        # Step 0: Already handled in start_consultation
        print("❓ Demographics question already sent")
        return
        
    elif current_step_name == "chief_complaint":
        # Step 1: Ask chief complaint question
        print("❓ Step 1: Asking chief complaint question")
        chief_complaint_question = "What brings you in today?"
        conversation_state["conversation_history"].append(f"Doctor: {chief_complaint_question}")
        send_to_pi(chief_complaint_question, "doctor_question")
        conversation_state["waiting_for_input"] = True
        return
        
    elif current_step_name in ["question_1", "question_2", "question_3", "question_4", "question_5"]:
        # Steps 2, 3, 5, 6, 7: Generate follow-up questions
        question_number = {"question_1": "first", "question_2": "second", "question_3": "third", "question_4": "fourth", "question_5": "fifth"}[current_step_name]
        print(f"❓ Step {conversation_state['current_step']}: Generating {question_number} follow-up question")
        question = run_clinical_iteration()
        conversation_state["conversation_history"].append(f"Doctor: {question}")
        send_to_pi(question, "doctor_question")
        conversation_state["waiting_for_input"] = True
        return
        
    elif current_step_name == "vitals":
        # Step 4: Request vital signs
        print("💓 Step 4: Requesting vital signs")
        vitals_message = "I need to check your vital signs including heart rate, oxygen levels, breathing rate, and blood pressure. Please use the pulse sensor."
        send_to_pi(vitals_message, "request_vitals")
        return
        
    elif current_step_name == "temperature":
        # Step 8: Request temperature
        print("🌡️ Step 8: Requesting temperature measurement")
        temp_message = "I need to check your body temperature. Please use the temperature sensor."
        send_to_pi(temp_message, "request_temperature")
        return
        
    elif current_step_name == "complete":
        # Step 9: Generate final vignette and complete
        print("🏁 Step 9: Completing consultation")
        final_vignette = generate_patient_vignette()
        send_to_pi("Based on our consultation, here is your comprehensive medical summary:", "vignette_summary", {
            "vignette_summary": final_vignette
        })
        return
        
    else:
        print(f"❌ Unknown step: {current_step_name}")

# ============================================================================
# WEBSOCKET EVENTS
# ============================================================================

@socketio.on('connect')
def handle_connect():
    print(f"🔗 Client connected: {request.sid}")

@socketio.on('disconnect')
def handle_disconnect():
    if request.sid in connected_pis:
        pi_id = connected_pis[request.sid]
        del connected_pis[request.sid]
        print(f"🔌 Raspberry Pi disconnected: {pi_id}")

@socketio.on('register_pi')
def handle_pi_registration(data):
    pi_id = data.get('pi_id', 'default')
    connected_pis[request.sid] = pi_id
    print(f"📱 Raspberry Pi registered: {pi_id} (Session: {request.sid})")
    
    # Send initial system message
    emit('doctor_message', {
        'type': 'system',
        'message': 'Connected to Progression AI Doctor Backend'
    })
    
    print(f"🔄 Pi registered - ready for consultation")

@socketio.on('start_consultation')
def handle_start_consultation(data):
    """Handle consultation start request from Pi"""
    print(f"🩺 Consultation start requested: {data}")
    
    # Reset progression state
    conversation_state["current_step"] = 0
    conversation_state["conversation_history"] = []
    conversation_state["waiting_for_input"] = True
    conversation_state["chief_complaint"] = ""
    
    # Send mandatory demographics question (Step 0)
    demographics_question = "Before we begin, please tell me your name, age, and gender."
    
    emit('doctor_message', {
        'type': 'doctor_question', 
        'message': demographics_question
    })
    
    conversation_state["conversation_history"].append(f"Doctor: {demographics_question}")
    
    print(f"📤 Step 0: Sent demographics question: {demographics_question}")

@socketio.on('patient_response')
def handle_patient_response(data):
    """Handle patient response and advance progression"""
    response = data.get('response', '')
    print(f"👤 Patient response: {response}")
    
    if not conversation_state["waiting_for_input"]:
        print("⚠️ Not waiting for input")
        return
    
    # Add response to conversation history
    conversation_state["conversation_history"].append(f"Patient: {response}")
    
    # Handle first response (demographics)
    if conversation_state["current_step"] == 0:
        conversation_state["demographics"] = response
        print(f"👤 Demographics collected: {response}")
    # Handle second response (chief complaint)
    elif conversation_state["current_step"] == 1:
        conversation_state["chief_complaint"] = response
        print(f"🩺 Chief complaint collected: {response}")
    
    # Advance to next step
    conversation_state["current_step"] += 1
    conversation_state["waiting_for_input"] = False
    
    # Process next step
    threading.Thread(target=process_hardcoded_step, daemon=True).start()

# ============================================================================
# FLASK API ROUTES - SEPARATED ENDPOINTS
# ============================================================================

@app.route('/api/vitals', methods=['POST'])
def receive_vitals():
    """Receive vitals data and advance progression"""
    data = request.json
    patient_data["vitals"] = data
    
    conversation_state["vitals_collected"] = True
    
    hr = data.get('heart_rate', 'N/A')
    spo2 = data.get('spo2', 'N/A') 
    rr = data.get('respiratory_rate', 'N/A')
    sbp = data.get('systolic_bp', 'N/A')
    dbp = data.get('diastolic_bp', 'N/A')
    
    print(f"✅ VITALS RECEIVED: HR: {hr}, SpO2: {spo2}, RR: {rr}, BP: {sbp}/{dbp}")
    
    # Include BP in summary
    vitals_summary = f"Vitals collected - HR: {hr} BPM, SpO2: {spo2}%, RR: {rr} breaths/min, BP: {sbp}/{dbp} mmHg"
    conversation_state["conversation_history"].append(f"System: {vitals_summary}")
    
    # Advance to next step (question_3)
    conversation_state["current_step"] += 1
    threading.Thread(target=process_hardcoded_step, daemon=True).start()
    
    return jsonify({
        "status": "vitals received - advancing to next step",
        "next_step": get_current_step_name(),
        "data": data
    }), 200

@app.route('/api/temperature', methods=['POST'])
def receive_temperature():
    """Receive temperature data and advance progression"""
    data = request.json
    patient_data["temperature"] = data
    
    conversation_state["temperature_collected"] = True
    
    temp = data.get('temperature', 'N/A')
    
    print(f"✅ TEMPERATURE RECEIVED: {temp}°F")
    
    # Add temperature info to conversation
    temp_summary = f"Body temperature measured: {temp}°F"
    conversation_state["conversation_history"].append(f"System: {temp_summary}")
    
    # Advance to completion step
    conversation_state["current_step"] += 1
    threading.Thread(target=process_hardcoded_step, daemon=True).start()
    
    return jsonify({
        "status": "temperature received - completing consultation",
        "next_step": get_current_step_name(),
        "data": data
    }), 200

@app.route('/api/vision', methods=['POST'])  
def receive_vision():
    """Receive Claude vision analysis results from Pi and complete progression"""
    data = request.json
    patient_data["vision_analysis"] = data.get("analysis", "")
    
    conversation_state["vision_collected"] = True
    
    analysis = data.get("analysis", "")
    capture_type = data.get("capture_type", "unknown")
    
    print(f"✅ CLAUDE VISION ANALYSIS RECEIVED: {analysis[:100]}...")
    print(f"📷 Image source: {capture_type}")
    
    # Add vision info to conversation
    vision_summary = f"Visual examination completed: {analysis[:150]}..."
    conversation_state["conversation_history"].append(f"System: {vision_summary}")
    
    # Advance to completion step
    conversation_state["current_step"] += 1
    threading.Thread(target=process_hardcoded_step, daemon=True).start()
    
    return jsonify({
        "status": "vision analysis received - completing consultation",
        "next_step": "complete",
        "analysis_preview": analysis[:200],
        "capture_type": capture_type
    }), 200

@app.route('/api/ehr', methods=['POST'])  
def receive_ehr():
    """Legacy EHR endpoint - no longer used"""
    print("⚠️ EHR endpoint called but EHR processing is disabled")
    
    return jsonify({
        "status": "ehr processing disabled",
        "message": "This backend no longer processes EHR data"
    }), 200

@app.route('/status', methods=['GET'])
def get_status():
    """Get current system status"""
    model_info = model_client.get_model_info() if model_client else {"type": "No model loaded"}
    
    return jsonify({
        "status": "AI Doctor Backend",
        "model_type": "LOCAL_HF_MODEL",
        "progression": {
            "current_step": conversation_state["current_step"],
            "current_step_name": get_current_step_name(),
            "total_steps": len(progression_steps),
            "progression_steps": progression_steps,
            "waiting_for_input": conversation_state["waiting_for_input"],
            "chief_complaint": conversation_state["chief_complaint"],
            "demographics": conversation_state["demographics"]
        },
        "data_collected": {
            "vitals": conversation_state["vitals_collected"],
            "temperature": conversation_state["temperature_collected"],
            "vision": conversation_state["vision_collected"]
        },
        "patient_data": {
            "vitals": patient_data["vitals"] is not None,
            "temperature": patient_data["temperature"] is not None,
            "vision": patient_data["vision_analysis"] is not None
        },
        "formatted_clinical_data": patient_data["formatted_clinical_data"],
        "model_loaded": model_client is not None,
        "model_info": model_info,
        "connected_pis": len(connected_pis),
        "gpu_available": torch.cuda.is_available(),
        "gpu_memory": f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB" if torch.cuda.is_available() else "N/A",
        "sequence_type": "HARDCODED_PROGRESSION",
        "features": {
            "hardcoded_progression": True,
            "fixed_sequence": True,
            "no_gpt_triage": True,
            "ehr_integration": False,
            "local_claude_analysis": True,
            "local_model_reasoning": True,
            "vignette_summary_only": True
        }
    }), 200

def main():
    global model_client
    
    parser = argparse.ArgumentParser(description='AI Doctor Backend')
    parser.add_argument('--host', default='0.0.0.0', help='Host to bind to')
    parser.add_argument('--port', type=int, default=5000, help='Port to bind to')
    parser.add_argument('--no-model', action='store_true', help='Skip model loading for testing')
    args = parser.parse_args()
    
    print("🚀 AI Doctor Backend")
    print("🏥 NEW Fixed Sequence: Question → Question → Vitals → Question → Question → Question → Temperature → Complete")
    print(f"🧠 Model: {MODEL_PATH}")
    print(f"🔑 Token: {HF_TOKEN[:8]}..." if HF_TOKEN else "❌ No token provided")
    print(f"🎮 GPU Available: {torch.cuda.is_available()}")
    
    if torch.cuda.is_available():
        print(f"🔧 GPU Count: {torch.cuda.device_count()}")
        print(f"💾 GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    for i, step in enumerate(progression_steps):
        print(f"  Step {i}: {step}")
    
    print(f"\n📋 Step Details:")
    print(f"  0. demographics: 'Before we begin, please tell me your name, age, and gender.'")
    print(f"  1. chief_complaint: 'What brings you in today?'")
    print(f"  2. question_1: LOCAL MODEL generated follow-up question")
    print(f"  3. question_2: LOCAL MODEL generated follow-up question") 
    print(f"  4. vitals: Collect HR, SpO2, RR, BP")
    print(f"  5. question_3: LOCAL MODEL generated follow-up question")
    print(f"  6. question_4: LOCAL MODEL generated follow-up question")
    print(f"  7. question_5: LOCAL MODEL generated follow-up question")
    print(f"  8. temperature: Collect body temperature")
    print(f"  9. complete: Generate final vignette summary")
    
    print(f"\n🔄 Model Usage:")
    print(f"  • Vignette Generation: GPT-4o-mini")
    print(f"  • Image Analysis: Claude-3.5-Sonnet (on Pi)")
    print(f"  • Diagnostic Reasoning: LOCAL MODEL ({MODEL_PATH})")
    print(f"  • Question Generation: LOCAL MODEL ({MODEL_PATH})")
    print(f"  • Final Output: Patient Vignette Summary ONLY")
    
    print(f"\n🌐 Architecture:")
    print(f"  • Pi Client → Local Claude API (vision analysis)")
    print(f"  • Pi Client → Backend (processed data only)")
    print(f"  • Backend → Local Model (clinical reasoning)")
    print(f"  • No raw data transmission - only analysis results!")
    print(f"  • NO TREATMENT RECOMMENDATIONS - Medical summary only!")
    
    if not args.no_model:
        print(f"\n🔄 Loading local model...")
        model_client = LocalModelInference(MODEL_PATH)
        
    else:
        print("\n⚠️ Skipping model loading (testing mode)")
    
    print(f"\n🌐 Starting server on {args.host}:{args.port}...")
    print(f"\n📡 API Endpoints:")
    print(f"  POST /api/vitals - HR, SpO2, RR, BP (advances progression)")
    print(f"  POST /api/temperature - Body temperature (advances progression)")
    print(f"  POST /api/vision - Claude analysis results (completes progression)")
    print(f"  POST /api/ehr - Legacy endpoint (disabled)")
    print(f"  GET /status - System status with progression info")
    
    print(f"\n🔄 WebSocket Events:")
    print(f"  register_pi - Register Raspberry Pi client")
    print(f"  patient_response - Receive patient responses (advances progression)")
    print(f"  doctor_message - Send messages to Pi")
    
    socketio.run(app, host=args.host, port=args.port, debug=False, allow_unsafe_werkzeug=True)

if __name__ == "__main__":
    main()