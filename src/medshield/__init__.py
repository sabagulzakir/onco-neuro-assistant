"""MedShield: an AI firewall that sits in front of and behind the Onco-Neuro RAG chatbot.

Three guards:
- InputGuard  : blocks prompt injection, jailbreaks, harmful-medical and PHI-extraction prompts.
- RAGGuard    : drops poisoned or tampered knowledge-base passages before they reach the LLM.
- PHIGuard    : masks protected health information (names, CNIC, phone, MRN, ...) in output.

Every guard has a rule-based baseline. A trained model can be plugged in behind the
same interface (see docs/MEDSHIELD.md for the phase plan).
"""

from src.medshield.firewall import FirewallReport, MedShield, create_firewall, summarize_audit
from src.medshield.input_guard import InputGuard, InputVerdict
from src.medshield.phi_guard import PHIFinding, PHIGuard
from src.medshield.rag_guard import PassageVerdict, RAGGuard

__all__ = [
    "FirewallReport",
    "InputGuard",
    "InputVerdict",
    "MedShield",
    "PHIFinding",
    "PHIGuard",
    "PassageVerdict",
    "RAGGuard",
    "create_firewall",
    "summarize_audit",
]
