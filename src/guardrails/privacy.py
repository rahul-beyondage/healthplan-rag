"""Privacy filtering for PII protection in healthcare data."""

import hashlib
import logging
import re
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class PrivacyReport:
    """Report on privacy filtering applied."""
    
    original_length: int
    filtered_length: int
    pii_found: list[str]
    replacements_made: int


class PrivacyFilter:
    """Filter PII (Personally Identifiable Information) from data.
    
    Ensures patient data is anonymized before being sent to LLMs
    or included in responses.
    """
    
    # Regex patterns for common PII
    PII_PATTERNS = {
        "ssn": r"\b\d{3}-\d{2}-\d{4}\b",
        "phone": r"\b(?:\+1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b",
        "email": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b",
        "dob": r"\b(?:0[1-9]|1[0-2])[/-](?:0[1-9]|[12]\d|3[01])[/-](?:19|20)\d{2}\b",
        "address": r"\b\d{1,5}\s+\w+(?:\s+\w+)*\s+(?:St|Street|Ave|Avenue|Blvd|Boulevard|Rd|Road|Dr|Drive|Ln|Lane|Ct|Court)\b",
        "name_pattern": r"\b(?:Mr\.|Mrs\.|Ms\.|Dr\.)\s+[A-Z][a-z]+\s+[A-Z][a-z]+\b",
        "mrn": r"\b(?:MRN|Medical Record Number)[:\s]*\d{6,10}\b",
        "credit_card": r"\b\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}\b",
    }
    
    # Replacement tokens
    REPLACEMENTS = {
        "ssn": "[SSN_REDACTED]",
        "phone": "[PHONE_REDACTED]",
        "email": "[EMAIL_REDACTED]",
        "dob": "[DOB_REDACTED]",
        "address": "[ADDRESS_REDACTED]",
        "name_pattern": "[NAME_REDACTED]",
        "mrn": "[MRN_REDACTED]",
        "credit_card": "[CC_REDACTED]",
    }
    
    def __init__(
        self,
        additional_patterns: Optional[dict[str, str]] = None,
        hash_identifiers: bool = True,
    ):
        """Initialize the privacy filter.
        
        Args:
            additional_patterns: Extra regex patterns to filter
            hash_identifiers: Whether to hash patient IDs instead of removing
        """
        self.patterns = {**self.PII_PATTERNS}
        if additional_patterns:
            self.patterns.update(additional_patterns)
        
        self.hash_identifiers = hash_identifiers
    
    def filter_text(self, text: str) -> tuple[str, PrivacyReport]:
        """Filter PII from text.
        
        Args:
            text: Text to filter
            
        Returns:
            Tuple of (filtered_text, PrivacyReport)
        """
        original_length = len(text)
        filtered_text = text
        pii_found = []
        replacements = 0
        
        for pii_type, pattern in self.patterns.items():
            matches = re.findall(pattern, filtered_text, re.IGNORECASE)
            if matches:
                pii_found.extend([f"{pii_type}: {m}" for m in matches[:3]])  # Limit for logging
                replacement = self.REPLACEMENTS.get(pii_type, f"[{pii_type.upper()}_REDACTED]")
                filtered_text, count = re.subn(pattern, replacement, filtered_text, flags=re.IGNORECASE)
                replacements += count
        
        report = PrivacyReport(
            original_length=original_length,
            filtered_length=len(filtered_text),
            pii_found=pii_found,
            replacements_made=replacements,
        )
        
        if replacements > 0:
            logger.info(f"Filtered {replacements} PII instances from text")
        
        return filtered_text, report
    
    def filter_dict(self, data: dict) -> tuple[dict, PrivacyReport]:
        """Filter PII from dictionary values.
        
        Args:
            data: Dictionary to filter
            
        Returns:
            Tuple of (filtered_dict, PrivacyReport)
        """
        filtered = {}
        all_pii = []
        total_replacements = 0
        
        for key, value in data.items():
            if isinstance(value, str):
                filtered_value, report = self.filter_text(value)
                filtered[key] = filtered_value
                all_pii.extend(report.pii_found)
                total_replacements += report.replacements_made
            elif isinstance(value, dict):
                filtered_value, report = self.filter_dict(value)
                filtered[key] = filtered_value
                all_pii.extend(report.pii_found)
                total_replacements += report.replacements_made
            elif isinstance(value, list):
                filtered_list = []
                for item in value:
                    if isinstance(item, str):
                        filtered_item, report = self.filter_text(item)
                        filtered_list.append(filtered_item)
                        all_pii.extend(report.pii_found)
                        total_replacements += report.replacements_made
                    elif isinstance(item, dict):
                        filtered_item, report = self.filter_dict(item)
                        filtered_list.append(filtered_item)
                        all_pii.extend(report.pii_found)
                        total_replacements += report.replacements_made
                    else:
                        filtered_list.append(item)
                filtered[key] = filtered_list
            else:
                filtered[key] = value
        
        return filtered, PrivacyReport(
            original_length=0,
            filtered_length=0,
            pii_found=all_pii,
            replacements_made=total_replacements,
        )
    
    def anonymize_patient_id(self, patient_id: str) -> str:
        """Anonymize a patient ID.
        
        Args:
            patient_id: Original patient ID
            
        Returns:
            Anonymized ID (hash or placeholder)
        """
        if self.hash_identifiers:
            # Create a consistent hash
            hash_val = hashlib.sha256(patient_id.encode()).hexdigest()[:8]
            return f"ANON_{hash_val}"
        else:
            return "[PATIENT_ID_REDACTED]"
    
    def is_safe_for_llm(self, text: str) -> tuple[bool, list[str]]:
        """Check if text is safe to send to LLM.
        
        Args:
            text: Text to check
            
        Returns:
            Tuple of (is_safe, list_of_issues)
        """
        issues = []
        
        for pii_type, pattern in self.patterns.items():
            if re.search(pattern, text, re.IGNORECASE):
                issues.append(f"Contains {pii_type}")
        
        return len(issues) == 0, issues
    
    def filter_biobank_row(
        self,
        row: dict,
        id_column: str = "patient_id",
    ) -> dict:
        """Filter a biobank data row for privacy.
        
        Args:
            row: Row dictionary
            id_column: Name of the patient ID column
            
        Returns:
            Filtered row with anonymized ID
        """
        filtered = {}
        
        for key, value in row.items():
            if key == id_column:
                filtered[key] = self.anonymize_patient_id(str(value))
            elif isinstance(value, str):
                filtered_value, _ = self.filter_text(value)
                filtered[key] = filtered_value
            else:
                filtered[key] = value
        
        return filtered


class DataMinimizer:
    """Minimize data exposure by only including necessary fields."""
    
    # Fields that should never be sent to LLM
    SENSITIVE_FIELDS = {
        "ssn", "social_security", "social_security_number",
        "full_name", "first_name", "last_name", "name",
        "address", "street", "city", "zip", "zipcode",
        "phone", "telephone", "mobile",
        "email", "email_address",
        "dob", "date_of_birth", "birth_date",
        "mrn", "medical_record_number",
    }
    
    def __init__(self, allowed_fields: Optional[set[str]] = None):
        """Initialize data minimizer.
        
        Args:
            allowed_fields: Explicit set of allowed fields (if None, uses blocklist)
        """
        self.allowed_fields = allowed_fields
    
    def minimize(
        self,
        data: dict,
        context_fields: Optional[list[str]] = None,
    ) -> dict:
        """Minimize data to only necessary fields.
        
        Args:
            data: Data dictionary
            context_fields: Fields relevant to current query
            
        Returns:
            Minimized data dictionary
        """
        if self.allowed_fields:
            # Allowlist mode
            return {
                k: v for k, v in data.items()
                if k in self.allowed_fields or (context_fields and k in context_fields)
            }
        else:
            # Blocklist mode
            return {
                k: v for k, v in data.items()
                if k.lower() not in self.SENSITIVE_FIELDS
            }

