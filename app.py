"""
app.py - Streamlit UI for NSG RAG Knowledge Base

Features:
- Button to rebuild index from NSG exports
- Text input for natural language queries
- RAG-powered answers
- Table of retrieved chunks
- Interactive graph visualization
- Subscription browser and selection
"""

import os
import ssl
import warnings

# Disable SSL verification for corporate environments (must be before other imports)
warnings.filterwarnings('ignore', message='Unverified HTTPS request')
ssl._create_default_https_context = ssl._create_unverified_context
os.environ['CURL_CA_BUNDLE'] = ''
os.environ['REQUESTS_CA_BUNDLE'] = ''
os.environ['SSL_CERT_FILE'] = ''
os.environ['HF_HUB_DISABLE_SSL_VERIFICATION'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '0'

# Patch requests before importing
import requests
from requests.adapters import HTTPAdapter
old_request = requests.Session.request
def patched_request(self, method, url, **kwargs):
    kwargs['verify'] = False
    return old_request(self, method, url, **kwargs)
requests.Session.request = patched_request

import urllib3
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

import streamlit as st
import pandas as pd
from pathlib import Path
import networkx as nx
from pyvis.network import Network
import tempfile
import json

# Import project modules
from ingest_nsg import NSG_DATA_DIR, ASG_DATA_DIR
from build_index_tfidf import build_index, get_index_stats, DATA_DIR, CHUNKS_PATH
from graph_model import build_graph_from_chunks, load_graph_from_chunks_file, NSGGraph
from rag_engine import answer, retrieve, clear_cache

# Page configuration
st.set_page_config(
    page_title="NSG RAG Knowledge Base",
    page_icon="🔒",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .stAlert {
        margin-top: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .graph-container {
        border: 1px solid #ddd;
        border-radius: 0.5rem;
        padding: 0.5rem;
        background: white;
    }
</style>
""", unsafe_allow_html=True)


def get_subscriptions_from_folder() -> list:
    """Get list of subscriptions from folder structure."""
    data_path = Path(NSG_DATA_DIR)
    if not data_path.exists():
        return []
    
    subscriptions = []
    for folder in sorted(data_path.iterdir()):
        if folder.is_dir():
            csv_count = len(list(folder.glob("*.csv")))
            json_count = len(list(folder.glob("*.json")))
            total_files = csv_count + json_count
            subscriptions.append({
                "name": folder.name,
                "path": str(folder),
                "file_count": total_files,
                "csv_count": csv_count,
                "json_count": json_count
            })
    return subscriptions


def get_indexed_subscriptions() -> list:
    """Get list of subscriptions that are in the index."""
    if not CHUNKS_PATH.exists():
        return []
    
    try:
        with open(CHUNKS_PATH, 'r', encoding='utf-8') as f:
            chunks = json.load(f)
        
        subscriptions = {}
        for chunk in chunks:
            sub_name = chunk['metadata'].get('subscription_name', 'Unknown')
            if sub_name not in subscriptions:
                subscriptions[sub_name] = {"name": sub_name, "rule_count": 0, "nsgs": set()}
            subscriptions[sub_name]["rule_count"] += 1
            subscriptions[sub_name]["nsgs"].add(chunk['metadata'].get('nsg_name', ''))
        
        result = []
        for name, data in sorted(subscriptions.items()):
            result.append({
                "name": name,
                "rule_count": data["rule_count"],
                "nsg_count": len(data["nsgs"])
            })
        return result
    except Exception:
        return []


def init_session_state():
    """Initialize session state variables."""
    if 'index_built' not in st.session_state:
        st.session_state.index_built = (DATA_DIR / "nsg_faiss.index").exists()
    
    if 'graph' not in st.session_state:
        st.session_state.graph = None
    
    if 'last_query' not in st.session_state:
        st.session_state.last_query = ""
    
    if 'last_results' not in st.session_state:
        st.session_state.last_results = None
    
    if 'selected_subscriptions' not in st.session_state:
        st.session_state.selected_subscriptions = []
    
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []
    
    if 'search_selected_subs' not in st.session_state:
        st.session_state.search_selected_subs = []


def load_graph_if_needed() -> NSGGraph:
    """Load or get cached graph."""
    if st.session_state.graph is None:
        try:
            st.session_state.graph = load_graph_from_chunks_file()
        except FileNotFoundError:
            return None
    return st.session_state.graph


def filter_results_by_subscription(results: list, subscriptions: list) -> list:
    """Filter results to only include selected subscriptions."""
    if not subscriptions:
        return results
    return [r for r in results if r['metadata'].get('subscription_name', '') in subscriptions]


# ==================== Rule Manager Functions ====================

def normalize_port(port_str: str) -> set:
    """Normalize port string to a set of port numbers."""
    if not port_str or port_str == '*':
        return {'*'}
    
    ports = set()
    for part in str(port_str).split(','):
        part = part.strip()
        if '-' in part:
            try:
                start, end = part.split('-')
                for p in range(int(start), int(end) + 1):
                    ports.add(str(p))
            except:
                ports.add(part)
        else:
            ports.add(part)
    return ports


def normalize_address(addr: str) -> str:
    """Normalize address for comparison."""
    if not addr:
        return '*'
    addr = str(addr).strip().lower()
    if addr in ['*', 'any', '0.0.0.0/0', '']:
        return '*'
    return addr


def is_default_rule(priority: int) -> bool:
    """Check if rule is a default rule (priority 3000-4096)."""
    try:
        p = int(priority)
        return 3000 <= p <= 4096
    except:
        return False


def find_matching_rules(chunks: list, criteria: dict) -> list:
    """
    Find rules that match or overlap with the given criteria.
    Ignores default rules (priority 3000-4096).
    
    criteria: {
        'direction': 'Inbound'/'Outbound',
        'protocol': 'TCP'/'UDP'/'*',
        'source': source address/CIDR,
        'source_port': port or '*',
        'destination': destination address/CIDR,
        'destination_port': port or port range,
        'access': 'Allow'/'Deny',
        'subscription': optional subscription filter,
        'nsg_name': optional NSG filter
    }
    """
    matches = []
    
    req_direction = criteria.get('direction', '').lower()
    req_protocol = criteria.get('protocol', '*').lower()
    req_source = normalize_address(criteria.get('source', '*'))
    req_dest = normalize_address(criteria.get('destination', '*'))
    req_dest_ports = normalize_port(criteria.get('destination_port', '*'))
    req_access = criteria.get('access', '').lower()
    req_subscription = criteria.get('subscription', '')
    req_nsg = criteria.get('nsg_name', '')
    
    for chunk in chunks:
        meta = chunk['metadata']
        
        # Skip default rules (priority 3000-4096)
        if is_default_rule(meta.get('priority', 0)):
            continue
        
        # Filter by subscription if specified
        if req_subscription and meta.get('subscription_name', '') != req_subscription:
            continue
        
        # Filter by NSG if specified
        if req_nsg and meta.get('nsg_name', '') != req_nsg:
            continue
        
        # Check direction match
        rule_direction = str(meta.get('direction', '')).lower()
        if req_direction and rule_direction != req_direction:
            continue
        
        # Check protocol match
        rule_protocol = str(meta.get('protocol', '*')).lower()
        if req_protocol != '*' and rule_protocol != '*' and rule_protocol != req_protocol:
            continue
        
        # Check source overlap
        rule_source = normalize_address(meta.get('source', '*'))
        if req_source != '*' and rule_source != '*' and rule_source != req_source:
            # Basic overlap check - exact match or one is subset
            if not (req_source in rule_source or rule_source in req_source):
                continue
        
        # Check destination overlap
        rule_dest = normalize_address(meta.get('destination', '*'))
        if req_dest != '*' and rule_dest != '*' and rule_dest != req_dest:
            if not (req_dest in rule_dest or rule_dest in req_dest):
                continue
        
        # Check port overlap
        rule_dest_ports = normalize_port(meta.get('destination_port_range', '*'))
        if '*' not in req_dest_ports and '*' not in rule_dest_ports:
            if not req_dest_ports.intersection(rule_dest_ports):
                continue
        
        # Calculate match score
        score = 0
        match_details = []
        
        if rule_direction == req_direction:
            score += 1
            match_details.append("direction")
        
        if rule_protocol == req_protocol or rule_protocol == '*' or req_protocol == '*':
            score += 1
            match_details.append("protocol")
        
        if rule_source == req_source or rule_source == '*' or req_source == '*':
            score += 1
            match_details.append("source")
        
        if rule_dest == req_dest or rule_dest == '*' or req_dest == '*':
            score += 1
            match_details.append("destination")
        
        if '*' in rule_dest_ports or '*' in req_dest_ports or req_dest_ports.intersection(rule_dest_ports):
            score += 1
            match_details.append("ports")
        
        rule_access = str(meta.get('access', '')).lower()
        access_match = rule_access == req_access
        
        # For exact match: must match direction, protocol, AND port exactly (not wildcards)
        port_exact_match = False
        if req_dest_ports != {'*'} and rule_dest_ports != {'*'}:
            port_exact_match = req_dest_ports == rule_dest_ports or req_dest_ports.issubset(rule_dest_ports)
        
        # Exact match requires: same direction, same access, specific port match (not wildcard coverage)
        is_exact = (score >= 4 and access_match and port_exact_match and 
                   rule_direction == req_direction and 
                   (rule_protocol == req_protocol or rule_protocol == '*'))
        
        matches.append({
            'chunk': chunk,
            'score': score,
            'match_details': match_details,
            'access_match': access_match,
            'is_exact': is_exact,
            'is_conflict': score >= 4 and not access_match and port_exact_match
        })
    
    # Sort by score descending
    matches.sort(key=lambda x: x['score'], reverse=True)
    return matches


def analyze_rule_request(chunks: list, criteria: dict) -> dict:
    """
    Analyze a rule request and provide recommendations.
    Returns analysis with recommendation type and details.
    """
    matches = find_matching_rules(chunks, criteria)
    
    exact_matches = [m for m in matches if m['is_exact']]
    conflicts = [m for m in matches if m['is_conflict']]
    similar = [m for m in matches if m['score'] >= 3 and not m['is_exact'] and not m['is_conflict']]
    
    analysis = {
        'criteria': criteria,
        'exact_matches': exact_matches,
        'conflicts': conflicts,
        'similar_rules': similar,
        'all_matches': matches[:10],  # Top 10 matches
        'recommendation': None,
        'recommendation_details': None
    }
    
    if exact_matches:
        analysis['recommendation'] = 'EXISTS'
        analysis['recommendation_details'] = f"Rule already exists. Found {len(exact_matches)} exact match(es) that cover this traffic."
    elif conflicts:
        analysis['recommendation'] = 'CONFLICT'
        analysis['recommendation_details'] = f"Found {len(conflicts)} rule(s) with conflicting access (Allow vs Deny). Review before adding new rule."
    elif similar:
        analysis['recommendation'] = 'UPDATE'
        analysis['recommendation_details'] = f"Found {len(similar)} similar rule(s). Consider updating existing rule instead of creating new one."
    else:
        analysis['recommendation'] = 'CREATE'
        analysis['recommendation_details'] = "No matching rules found. A new rule is recommended."
    
    return analysis


def get_next_available_priority(chunks: list, nsg_name: str, direction: str, preferred_start: int = 100) -> int:
    """Get the next available priority for a rule in an NSG."""
    used_priorities = set()
    
    for chunk in chunks:
        meta = chunk['metadata']
        if meta.get('nsg_name') == nsg_name and str(meta.get('direction', '')).lower() == direction.lower():
            try:
                p = int(meta.get('priority', 0))
                if not is_default_rule(p):
                    used_priorities.add(p)
            except:
                pass
    
    # Find next available starting from preferred
    priority = preferred_start
    while priority in used_priorities and priority < 3000:
        priority += 10
    
    return priority if priority < 3000 else None


def generate_api_call(criteria: dict, operation: str, priority: int = None, rule_name: str = None) -> dict:
    """
    Generate Azure REST API call details for NSG rule operations.
    """
    subscription = criteria.get('subscription', '{subscription-id}')
    resource_group = criteria.get('resource_group', '{resource-group}')
    nsg_name = criteria.get('nsg_name', '{nsg-name}')
    
    if not rule_name:
        rule_name = f"Custom-{criteria.get('direction', 'Inbound')}-{criteria.get('protocol', 'Any')}-{criteria.get('destination_port', 'Any')}"
    
    if not priority:
        priority = 100
    
    base_url = f"https://management.azure.com/subscriptions/{subscription}/resourceGroups/{resource_group}/providers/Microsoft.Network/networkSecurityGroups/{nsg_name}/securityRules/{rule_name}"
    
    api_version = "2023-09-01"
    
    # Build rule properties
    rule_properties = {
        "properties": {
            "protocol": criteria.get('protocol', '*'),
            "sourceAddressPrefix": criteria.get('source', '*'),
            "sourcePortRange": criteria.get('source_port', '*'),
            "destinationAddressPrefix": criteria.get('destination', '*'),
            "destinationPortRange": criteria.get('destination_port', '*'),
            "access": criteria.get('access', 'Allow'),
            "priority": priority,
            "direction": criteria.get('direction', 'Inbound'),
            "description": criteria.get('description', f"Rule created via NSG Manager")
        }
    }
    
    if operation == 'CREATE' or operation == 'UPDATE':
        return {
            'method': 'PUT',
            'url': f"{base_url}?api-version={api_version}",
            'headers': {
                'Authorization': 'Bearer {access-token}',
                'Content-Type': 'application/json'
            },
            'body': rule_properties,
            'powershell': f'''# PowerShell - Create/Update NSG Rule
$subscriptionId = "{subscription}"
$resourceGroup = "{resource_group}"
$nsgName = "{nsg_name}"
$ruleName = "{rule_name}"

# Get NSG
$nsg = Get-AzNetworkSecurityGroup -Name $nsgName -ResourceGroupName $resourceGroup

# Add or Update Rule
$ruleConfig = @{{
    Name = $ruleName
    Protocol = "{criteria.get('protocol', '*')}"
    Direction = "{criteria.get('direction', 'Inbound')}"
    Priority = {priority}
    SourceAddressPrefix = "{criteria.get('source', '*')}"
    SourcePortRange = "{criteria.get('source_port', '*')}"
    DestinationAddressPrefix = "{criteria.get('destination', '*')}"
    DestinationPortRange = "{criteria.get('destination_port', '*')}"
    Access = "{criteria.get('access', 'Allow')}"
    Description = "{criteria.get('description', 'Rule created via NSG Manager')}"
}}

Add-AzNetworkSecurityRuleConfig @ruleConfig -NetworkSecurityGroup $nsg
Set-AzNetworkSecurityGroup -NetworkSecurityGroup $nsg
''',
            'azure_cli': f'''# Azure CLI - Create/Update NSG Rule
az network nsg rule create \\
  --resource-group "{resource_group}" \\
  --nsg-name "{nsg_name}" \\
  --name "{rule_name}" \\
  --priority {priority} \\
  --direction "{criteria.get('direction', 'Inbound')}" \\
  --access "{criteria.get('access', 'Allow')}" \\
  --protocol "{criteria.get('protocol', '*')}" \\
  --source-address-prefixes "{criteria.get('source', '*')}" \\
  --source-port-ranges "{criteria.get('source_port', '*')}" \\
  --destination-address-prefixes "{criteria.get('destination', '*')}" \\
  --destination-port-ranges "{criteria.get('destination_port', '*')}" \\
  --description "{criteria.get('description', 'Rule created via NSG Manager')}"
'''
        }
    
    elif operation == 'DELETE':
        return {
            'method': 'DELETE',
            'url': f"{base_url}?api-version={api_version}",
            'headers': {
                'Authorization': 'Bearer {access-token}'
            },
            'powershell': f'''# PowerShell - Delete NSG Rule
$nsg = Get-AzNetworkSecurityGroup -Name "{nsg_name}" -ResourceGroupName "{resource_group}"
Remove-AzNetworkSecurityRuleConfig -Name "{rule_name}" -NetworkSecurityGroup $nsg
Set-AzNetworkSecurityGroup -NetworkSecurityGroup $nsg
''',
            'azure_cli': f'''# Azure CLI - Delete NSG Rule
az network nsg rule delete \\
  --resource-group "{resource_group}" \\
  --nsg-name "{nsg_name}" \\
  --name "{rule_name}"
'''
        }
    
    return {}


def parse_natural_language_request(request_text: str) -> dict:
    """
    Parse a natural language rule request into structured criteria.
    Returns dict with parsed criteria.
    """
    import re
    text = request_text.lower()
    original_text = request_text  # Keep original for case-sensitive extraction
    criteria = {}
    
    # Direction
    if 'inbound' in text or 'incoming' in text or 'ingress' in text:
        criteria['direction'] = 'Inbound'
    elif 'outbound' in text or 'outgoing' in text or 'egress' in text:
        criteria['direction'] = 'Outbound'
    else:
        criteria['direction'] = 'Inbound'  # Default
    
    # Access
    if 'allow' in text or 'permit' in text or 'enable' in text or 'open' in text:
        criteria['access'] = 'Allow'
    elif 'deny' in text or 'block' in text or 'reject' in text or 'close' in text:
        criteria['access'] = 'Deny'
    else:
        criteria['access'] = 'Allow'  # Default
    
    # Protocol - set based on service if not explicitly mentioned
    if 'tcp' in text:
        criteria['protocol'] = 'TCP'
    elif 'udp' in text:
        criteria['protocol'] = 'UDP'
    elif 'icmp' in text:
        criteria['protocol'] = 'ICMP'
    
    # Common ports and their default protocols
    port_mappings = {
        'ssh': ('22', 'TCP'),
        'rdp': ('3389', 'TCP'),
        'http': ('80', 'TCP'),
        'https': ('443', 'TCP'),
        'sql': ('1433', 'TCP'),
        'mysql': ('3306', 'TCP'),
        'postgresql': ('5432', 'TCP'),
        'postgres': ('5432', 'TCP'),
        'redis': ('6379', 'TCP'),
        'mongodb': ('27017', 'TCP'),
        'mongo': ('27017', 'TCP'),
        'ftp': ('21', 'TCP'),
        'smtp': ('25', 'TCP'),
        'dns': ('53', 'UDP'),
        'ldap': ('389', 'TCP'),
        'ldaps': ('636', 'TCP'),
        'telnet': ('23', 'TCP'),
        'kerberos': ('88', 'TCP'),
        'ntp': ('123', 'UDP'),
        'snmp': ('161', 'UDP')
    }
    
    for service, (port, proto) in port_mappings.items():
        if service in text:
            criteria['destination_port'] = port
            if 'protocol' not in criteria:
                criteria['protocol'] = proto
            break
    
    # Extract port numbers - multiple patterns
    # Pattern: "port is 636" or "port 636" or "port: 636"
    port_patterns = [
        r'port\s+is\s+(\d+)',
        r'port\s*[:\-]?\s*(\d+)',
        r'ports?\s+(\d+)',
    ]
    
    for pattern in port_patterns:
        port_match = re.search(pattern, text)
        if port_match and 'destination_port' not in criteria:
            criteria['destination_port'] = port_match.group(1)
            break
    
    # Port range
    port_range_match = re.search(r'ports?\s*(\d+)\s*[-to]+\s*(\d+)', text)
    if port_range_match:
        criteria['destination_port'] = f"{port_range_match.group(1)}-{port_range_match.group(2)}"
    
    # Set default protocol if still not set
    if 'protocol' not in criteria:
        criteria['protocol'] = 'TCP'  # Default to TCP instead of *
    
    # IP/CIDR pattern - matches IPs with optional CIDR
    ip_pattern = r'(\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}(?:/\d{1,2})?)'
    
    # Extract comma-separated IPs pattern
    comma_ip_pattern = r'(\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}(?:/\d{1,2})?(?:\s*,\s*\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}(?:/\d{1,2})?)+)'
    
    # Service Tags (case-insensitive matching)
    service_tags = {
        'internet': 'Internet',
        'virtualnetwork': 'VirtualNetwork',
        'virtual network': 'VirtualNetwork',
        'vnet': 'VirtualNetwork',
        'azureloadbalancer': 'AzureLoadBalancer',
        'load balancer': 'AzureLoadBalancer',
        'azurecloud': 'AzureCloud',
        'azure cloud': 'AzureCloud'
    }
    
    # Parse "source" pattern - look for "source" followed by IP/CIDR
    source_patterns = [
        r'source\s*[-:=]?\s*(' + ip_pattern[1:-1] + r'(?:\s*,\s*' + ip_pattern[1:-1] + r')*)',
        r'from\s+(' + ip_pattern[1:-1] + r'(?:\s*,\s*' + ip_pattern[1:-1] + r')*)',
        r'source\s*[-:=]?\s*(\S+)',
    ]
    
    for pattern in source_patterns:
        source_match = re.search(pattern, original_text, re.IGNORECASE)
        if source_match:
            source_value = source_match.group(1).strip()
            # Check if it's a service tag
            found_tag = False
            for tag_key, tag_value in service_tags.items():
                if tag_key in source_value.lower():
                    criteria['source'] = tag_value
                    found_tag = True
                    break
            if not found_tag and re.search(ip_pattern, source_value):
                # It's an IP or comma-separated IPs
                criteria['source'] = source_value
            if 'source' in criteria:
                break
    
    # Parse "destination" pattern - look for "destination" followed by IP/CIDR
    dest_patterns = [
        r'destination\s*[-:=]?\s*(' + ip_pattern[1:-1] + r'(?:\s*,\s*' + ip_pattern[1:-1] + r')*)',
        r'to\s+(' + ip_pattern[1:-1] + r'(?:\s*,\s*' + ip_pattern[1:-1] + r')*)',
        r'dest\s*[-:=]?\s*(' + ip_pattern[1:-1] + r'(?:\s*,\s*' + ip_pattern[1:-1] + r')*)',
        r'destination\s*[-:=]?\s*(\S+)',
    ]
    
    for pattern in dest_patterns:
        dest_match = re.search(pattern, original_text, re.IGNORECASE)
        if dest_match:
            dest_value = dest_match.group(1).strip()
            # Check if it's a service tag
            found_tag = False
            for tag_key, tag_value in service_tags.items():
                if tag_key in dest_value.lower():
                    criteria['destination'] = tag_value
                    found_tag = True
                    break
            if not found_tag and re.search(ip_pattern, dest_value):
                # It's an IP or comma-separated IPs
                criteria['destination'] = dest_value
            if 'destination' in criteria:
                break
    
    # If still no source/destination, extract all IPs and assign based on position
    if 'source' not in criteria or 'destination' not in criteria:
        # Find all IPs in the text
        all_ips = re.findall(ip_pattern, original_text)
        
        if all_ips:
            if 'source' not in criteria:
                criteria['source'] = all_ips[0]
            if 'destination' not in criteria and len(all_ips) > 1:
                # Check if there are comma-separated IPs for destination
                remaining_ips = all_ips[1:]
                criteria['destination'] = ','.join(remaining_ips) if len(remaining_ips) > 1 else remaining_ips[0]
    
    # Check for service tags mentioned anywhere (fallback)
    if 'source' not in criteria:
        for tag_key, tag_value in service_tags.items():
            if tag_key in text:
                criteria['source'] = tag_value
                break
    
    # Set sensible defaults based on direction if still missing
    if 'source' not in criteria:
        criteria['source'] = 'VirtualNetwork'
    
    if 'destination' not in criteria:
        criteria['destination'] = 'VirtualNetwork'
    
    # Default port if not specified
    if 'destination_port' not in criteria:
        criteria['destination_port'] = '*'
    
    return criteria


def parse_multiple_rules(request_text: str) -> list:
    """
    Parse multiple rule requests from text.
    Each line describing a rule is parsed separately.
    Handles complex formats with source/destination IPs.
    Returns list of parsed rule criteria.
    """
    import re
    
    rules = []
    
    # First, normalize the text - replace common separators
    normalized = request_text.strip()
    
    # Split by newlines first (primary separator)
    lines = normalized.split('\n')
    
    processed_lines = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        
        # Remove leading numbers like "1." or "1)" or "1:" but ONLY at the very start
        # Be careful not to remove parts of IP addresses
        line = re.sub(r'^(\d{1,2})[.\):\-]\s+', '', line)
        
        if line:
            processed_lines.append(line)
    
    for line in processed_lines:
        if len(line) < 10:  # Skip very short lines
            continue
        
        # Check if line contains rule-related content
        rule_keywords = ['allow', 'deny', 'block', 'permit', 'enable', 'open', 'close', 
                        'inbound', 'outbound', 'port', 'tcp', 'udp', 'ssh', 'rdp', 
                        'http', 'https', 'from', 'to', 'source', 'destination', 'dest']
        
        # Also check if line contains IP addresses (likely a rule)
        has_ip = bool(re.search(r'\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}', line))
        has_keyword = any(kw in line.lower() for kw in rule_keywords)
        
        if not has_keyword and not has_ip:
            continue
        
        parsed = parse_natural_language_request(line)
        if parsed:
            parsed['original_request'] = line
            rules.append(parsed)
    
    return rules


def analyze_multiple_rules(chunks: list, rules: list, subscription_filter: str = None, nsg_filter: str = None) -> dict:
    """
    Analyze multiple rule requests and return consolidated results.
    Returns dict with:
    - rules_to_create: Rules that need to be created (not existing)
    - rules_existing: Rules that already exist
    - rules_conflict: Rules with conflicts
    - rules_update: Rules that should update existing ones
    """
    results = {
        'rules_to_create': [],
        'rules_existing': [],
        'rules_conflict': [],
        'rules_update': [],
        'all_analyses': []
    }
    
    for idx, rule in enumerate(rules):
        # Add filters
        if subscription_filter:
            rule['subscription'] = subscription_filter
        if nsg_filter:
            rule['nsg_name'] = nsg_filter
        
        # Fill defaults
        if 'direction' not in rule:
            rule['direction'] = 'Inbound'
        if 'access' not in rule:
            rule['access'] = 'Allow'
        if 'protocol' not in rule:
            rule['protocol'] = '*'
        if 'source' not in rule:
            rule['source'] = '*'
        if 'destination' not in rule:
            rule['destination'] = '*'
        if 'destination_port' not in rule:
            rule['destination_port'] = '*'
        if 'source_port' not in rule:
            rule['source_port'] = '*'
        
        # Analyze
        analysis = analyze_rule_request(chunks, rule)
        analysis['rule_index'] = idx + 1
        analysis['criteria'] = rule
        results['all_analyses'].append(analysis)
        
        # Categorize
        rec = analysis['recommendation']
        if rec == 'EXISTS':
            results['rules_existing'].append(analysis)
        elif rec == 'CONFLICT':
            results['rules_conflict'].append(analysis)
        elif rec == 'UPDATE':
            results['rules_update'].append(analysis)
        else:  # CREATE
            results['rules_to_create'].append(analysis)
    
    return results


def generate_implementation_summary(results: dict, chunks: list, nsg_name: str = None, subscription: str = None, resource_group: str = None) -> list:
    """
    Generate implementation-ready rule specifications with priorities.
    Returns list of rules ready for implementation.
    """
    implementation_rules = []
    
    # Get used priorities if NSG specified
    used_priorities = set()
    if nsg_name:
        for chunk in chunks:
            meta = chunk['metadata']
            if meta.get('nsg_name') == nsg_name:
                try:
                    p = int(meta.get('priority', 0))
                    if not is_default_rule(p):
                        used_priorities.add(p)
                except:
                    pass
    
    # Assign priorities
    current_priority = 100
    
    for analysis in results['rules_to_create']:
        criteria = analysis['criteria']
        
        # Find next available priority
        while current_priority in used_priorities and current_priority < 3000:
            current_priority += 10
        
        if current_priority >= 3000:
            current_priority = 100  # Reset and try to find gaps
            while current_priority in used_priorities and current_priority < 3000:
                current_priority += 1
        
        # Generate rule name
        port_part = criteria.get('destination_port', 'Any')
        if port_part == '*':
            port_part = 'Any'
        rule_name = f"Custom-{criteria.get('direction', 'In')[:3]}-{criteria.get('protocol', 'Any')}-{port_part}"
        
        # Clean up rule name
        rule_name = rule_name.replace('*', 'Any').replace('/', '-')[:80]
        
        impl_rule = {
            'rule_name': rule_name,
            'direction': criteria.get('direction', 'Inbound'),
            'access': criteria.get('access', 'Allow'),
            'protocol': criteria.get('protocol', '*'),
            'source': criteria.get('source', '*'),
            'source_port': criteria.get('source_port', '*'),
            'destination': criteria.get('destination', '*'),
            'destination_port': criteria.get('destination_port', '*'),
            'priority': current_priority,
            'description': criteria.get('original_request', 'Custom rule'),
            'subscription': subscription or '{subscription-id}',
            'resource_group': resource_group or '{resource-group}',
            'nsg_name': nsg_name or '{nsg-name}'
        }
        
        implementation_rules.append(impl_rule)
        used_priorities.add(current_priority)
        current_priority += 10
    
    return implementation_rules


def generate_batch_api_calls(implementation_rules: list, format_type: str = 'azure_cli') -> str:
    """
    Generate batch API calls for multiple rules.
    """
    if not implementation_rules:
        return "# No rules to implement"
    
    if format_type == 'azure_cli':
        lines = ["#!/bin/bash", "# Azure CLI - Batch NSG Rule Creation", ""]
        for rule in implementation_rules:
            lines.append(f"# Rule: {rule['rule_name']}")
            lines.append(f"az network nsg rule create \\")
            lines.append(f"  --resource-group \"{rule['resource_group']}\" \\")
            lines.append(f"  --nsg-name \"{rule['nsg_name']}\" \\")
            lines.append(f"  --name \"{rule['rule_name']}\" \\")
            lines.append(f"  --priority {rule['priority']} \\")
            lines.append(f"  --direction \"{rule['direction']}\" \\")
            lines.append(f"  --access \"{rule['access']}\" \\")
            lines.append(f"  --protocol \"{rule['protocol']}\" \\")
            lines.append(f"  --source-address-prefixes \"{rule['source']}\" \\")
            lines.append(f"  --source-port-ranges \"{rule['source_port']}\" \\")
            lines.append(f"  --destination-address-prefixes \"{rule['destination']}\" \\")
            lines.append(f"  --destination-port-ranges \"{rule['destination_port']}\" \\")
            lines.append(f"  --description \"{rule['description'][:200]}\"")
            lines.append("")
        return '\n'.join(lines)
    
    elif format_type == 'powershell':
        lines = ["# PowerShell - Batch NSG Rule Creation", ""]
        lines.append(f"$resourceGroup = \"{implementation_rules[0]['resource_group']}\"")
        lines.append(f"$nsgName = \"{implementation_rules[0]['nsg_name']}\"")
        lines.append("")
        lines.append("# Get NSG")
        lines.append("$nsg = Get-AzNetworkSecurityGroup -Name $nsgName -ResourceGroupName $resourceGroup")
        lines.append("")
        
        for rule in implementation_rules:
            lines.append(f"# Rule: {rule['rule_name']}")
            lines.append(f"Add-AzNetworkSecurityRuleConfig -NetworkSecurityGroup $nsg `")
            lines.append(f"  -Name \"{rule['rule_name']}\" `")
            lines.append(f"  -Protocol \"{rule['protocol']}\" `")
            lines.append(f"  -Direction \"{rule['direction']}\" `")
            lines.append(f"  -Priority {rule['priority']} `")
            lines.append(f"  -SourceAddressPrefix \"{rule['source']}\" `")
            lines.append(f"  -SourcePortRange \"{rule['source_port']}\" `")
            lines.append(f"  -DestinationAddressPrefix \"{rule['destination']}\" `")
            lines.append(f"  -DestinationPortRange \"{rule['destination_port']}\" `")
            lines.append(f"  -Access \"{rule['access']}\" `")
            lines.append(f"  -Description \"{rule['description'][:200]}\"")
            lines.append("")
        
        lines.append("# Apply all changes")
        lines.append("Set-AzNetworkSecurityGroup -NetworkSecurityGroup $nsg")
        return '\n'.join(lines)
    
    else:  # JSON for REST API
        rules_json = []
        for rule in implementation_rules:
            rules_json.append({
                "name": rule['rule_name'],
                "properties": {
                    "protocol": rule['protocol'],
                    "sourceAddressPrefix": rule['source'],
                    "sourcePortRange": rule['source_port'],
                    "destinationAddressPrefix": rule['destination'],
                    "destinationPortRange": rule['destination_port'],
                    "access": rule['access'],
                    "priority": rule['priority'],
                    "direction": rule['direction'],
                    "description": rule['description'][:200]
                }
            })
        return json.dumps(rules_json, indent=2)


# ==================== End Rule Manager Functions ====================


def render_subscription_graph(graph: NSGGraph, selected_subscriptions: list = None) -> tuple:
    """
    Create a subscription-level overview graph showing Subscriptions -> NSGs/ASGs.
    If selected_subscriptions is provided, only show those subscriptions.
    Returns (html, error_message) tuple.
    """
    if graph is None:
        return None, "Graph is None"
    
    try:
        # Create pyvis network - use notebook=True for proper embedding
        net = Network(
            height="600px",
            width="100%",
            bgcolor="#ffffff",
            font_color="#333333",
            directed=True,
            notebook=True,  # Required for proper Streamlit embedding
            cdn_resources='in_line'  # Embed all resources inline
        )
        
        # Configure with simpler physics for faster rendering
        net.set_options("""
        {
            "nodes": {
                "font": {"size": 14}
            },
            "edges": {
                "arrows": {"to": {"enabled": true, "scaleFactor": 0.5}},
                "smooth": {"type": "continuous"}
            },
            "physics": {
                "enabled": true,
                "solver": "forceAtlas2Based",
                "forceAtlas2Based": {
                    "gravitationalConstant": -100,
                    "centralGravity": 0.01,
                    "springLength": 150,
                    "springConstant": 0.08
                },
                "stabilization": {"iterations": 100, "fit": true}
            },
            "interaction": {
                "hover": true,
                "tooltipDelay": 100,
                "zoomView": true,
                "dragView": true
            }
        }
        """)
        
        # Get all subscription nodes from the graph (node_type attribute is used, not type)
        all_subs = [(n, d.get('subscription_name', n)) for n, d in graph.graph.nodes(data=True) if d.get('node_type') == 'Subscription']
        
        # Filter if selected - match by subscription_name attribute
        if selected_subscriptions:
            subs_to_show = [(node_id, sub_name) for node_id, sub_name in all_subs if sub_name in selected_subscriptions]
        else:
            subs_to_show = all_subs
        
        if not subs_to_show:
            return None, f"No subscriptions to show (all_subs={len(all_subs)}, selected={selected_subscriptions})"
        
        nodes_added = 0
        edges_added = 0
        added_nodes = set()  # Track added nodes to avoid duplicates
        
        # Color scheme for all node types
        colors = {
            "Subscription": "#4CAF50",    # Green
            "ResourceGroup": "#795548",    # Brown
            "VNet": "#00BCD4",             # Cyan
            "Subnet": "#009688",           # Teal
            "NSG": "#2196F3",              # Blue
            "ASG": "#9C27B0",              # Purple
            "VM": "#E91E63",               # Pink
            "IP": "#FF5722"                # Deep Orange
        }
        
        shapes = {
            "Subscription": "diamond",
            "ResourceGroup": "square",
            "VNet": "hexagon",
            "Subnet": "ellipse",
            "NSG": "box",
            "ASG": "triangle",
            "VM": "star",
            "IP": "dot"
        }
        
        # Add nodes and edges with full hierarchy
        for sub_node_id, sub_name in subs_to_show:
            # Add subscription node
            display_label = sub_name[:25] + "..." if len(sub_name) > 25 else sub_name
            net.add_node(
                str(sub_node_id),
                label=display_label,
                title=f"Subscription: {sub_name}",
                color=colors["Subscription"],
                shape=shapes["Subscription"],
                size=35
            )
            added_nodes.add(str(sub_node_id))
            nodes_added += 1
            
            # Get all successors and add them with proper hierarchy
            def add_successors_recursively(parent_id, depth=0, max_depth=5):
                nonlocal nodes_added, edges_added
                if depth >= max_depth:
                    return
                
                for successor in graph.graph.successors(parent_id):
                    node_data = graph.graph.nodes[successor]
                    node_type = node_data.get('node_type', 'Unknown')
                    str_successor = str(successor)
                    
                    # Skip rule nodes in overview (too many)
                    if node_type == 'Rule':
                        continue
                    
                    if str_successor not in added_nodes:
                        label = node_data.get('label', str_successor)
                        display_label = label[:20] + "..." if len(label) > 20 else label
                        
                        # Build tooltip based on node type
                        if node_type == "ResourceGroup":
                            title = f"Resource Group: {label}"
                        elif node_type == "VNet":
                            title = f"VNet: {label}"
                        elif node_type == "Subnet":
                            title = f"Subnet: {label}\nNSG: {node_data.get('nsg_name', 'N/A')}"
                        elif node_type == "NSG":
                            rules = [n for n in graph.graph.successors(successor) if graph.graph.nodes[n].get('node_type') == 'Rule']
                            title = f"NSG: {label}\nRules: {len(rules)}\nVNet: {node_data.get('vnet_name', 'N/A')}\nSubnet: {node_data.get('subnet_name', 'N/A')}"
                        elif node_type == "ASG":
                            nsgs = node_data.get('all_effective_nsgs', 'N/A')
                            title = f"ASG: {label}\nNSGs: {nsgs}\nServers: {node_data.get('all_servers', 'N/A')[:100]}"
                        elif node_type == "VM":
                            title = f"Server: {label}\nPrivate IP: {node_data.get('private_ip', 'N/A')}\nNIC: {node_data.get('nic_name', 'N/A')}"
                        elif node_type == "IP":
                            title = f"IP Address: {label}\nVM: {node_data.get('vm_name', 'N/A')}"
                        else:
                            title = f"{node_type}: {label}"
                        
                        net.add_node(
                            str_successor,
                            label=display_label,
                            title=title,
                            color=colors.get(node_type, "#999999"),
                            shape=shapes.get(node_type, "dot"),
                            size=20 if node_type in ["VM", "IP"] else 25
                        )
                        added_nodes.add(str_successor)
                        nodes_added += 1
                    
                    # Add edge if not exists
                    edge_data = graph.graph.get_edge_data(parent_id, successor, default={})
                    rel = edge_data.get('relationship', '')
                    edge_color = colors.get(node_type, "#999999")
                    net.add_edge(str(parent_id), str_successor, title=rel, color=edge_color)
                    edges_added += 1
                    
                    # Recurse for children (limit depth for performance)
                    add_successors_recursively(successor, depth + 1, max_depth)
            
            # Start recursive traversal from subscription
            add_successors_recursively(sub_node_id, depth=0, max_depth=7)
        
        if nodes_added == 0:
            return None, "No nodes were added to the graph"
        
        # Generate HTML - handle Unicode properly
        import tempfile
        import os
        
        try:
            # Get the HTML content first
            html = net.generate_html()
            
            # Add legend and zoom controls
            legend_and_controls = '''
            <style>
                .graph-legend {
                    position: absolute;
                    top: 10px;
                    left: 10px;
                    z-index: 1000;
                    background: rgba(255,255,255,0.95);
                    border: 1px solid #ccc;
                    border-radius: 8px;
                    padding: 12px;
                    font-family: Arial, sans-serif;
                    font-size: 12px;
                    box-shadow: 0 2px 8px rgba(0,0,0,0.15);
                }
                .legend-title {
                    font-weight: bold;
                    margin-bottom: 8px;
                    font-size: 13px;
                    color: #333;
                }
                .legend-item {
                    display: flex;
                    align-items: center;
                    margin: 4px 0;
                }
                .legend-icon {
                    width: 20px;
                    height: 20px;
                    margin-right: 8px;
                    display: flex;
                    align-items: center;
                    justify-content: center;
                }
                .legend-diamond {
                    width: 12px;
                    height: 12px;
                    background: #4CAF50;
                    transform: rotate(45deg);
                }
                .legend-square {
                    width: 12px;
                    height: 12px;
                    background: #795548;
                    border-radius: 2px;
                }
                .legend-hexagon {
                    width: 14px;
                    height: 14px;
                    background: #00BCD4;
                    clip-path: polygon(50% 0%, 100% 25%, 100% 75%, 50% 100%, 0% 75%, 0% 25%);
                }
                .legend-ellipse {
                    width: 16px;
                    height: 10px;
                    background: #009688;
                    border-radius: 50%;
                }
                .legend-box {
                    width: 14px;
                    height: 10px;
                    background: #2196F3;
                    border-radius: 2px;
                }
                .legend-triangle {
                    width: 0;
                    height: 0;
                    border-left: 7px solid transparent;
                    border-right: 7px solid transparent;
                    border-bottom: 12px solid #9C27B0;
                }
                .legend-star {
                    width: 14px;
                    height: 14px;
                    background: #E91E63;
                    clip-path: polygon(50% 0%, 61% 35%, 98% 35%, 68% 57%, 79% 91%, 50% 70%, 21% 91%, 32% 57%, 2% 35%, 39% 35%);
                }
                .legend-dot {
                    width: 10px;
                    height: 10px;
                    background: #FF5722;
                    border-radius: 50%;
                }
                .zoom-controls {
                    position: absolute;
                    top: 10px;
                    right: 10px;
                    z-index: 1000;
                    display: flex;
                    flex-direction: column;
                    gap: 5px;
                }
                .zoom-btn {
                    width: 36px;
                    height: 36px;
                    border: 1px solid #ccc;
                    border-radius: 4px;
                    background: white;
                    cursor: pointer;
                    font-size: 18px;
                    font-weight: bold;
                    display: flex;
                    align-items: center;
                    justify-content: center;
                    box-shadow: 0 2px 4px rgba(0,0,0,0.1);
                }
                .zoom-btn:hover {
                    background: #f0f0f0;
                }
                .zoom-btn:active {
                    background: #e0e0e0;
                }
            </style>
            <div class="graph-legend">
                <div class="legend-title">🌐 Azure Network Topology</div>
                <div class="legend-item">
                    <div class="legend-icon"><div class="legend-diamond"></div></div>
                    <span>Subscription</span>
                </div>
                <div class="legend-item">
                    <div class="legend-icon"><div class="legend-square"></div></div>
                    <span>Resource Group</span>
                </div>
                <div class="legend-item">
                    <div class="legend-icon"><div class="legend-hexagon"></div></div>
                    <span>VNet</span>
                </div>
                <div class="legend-item">
                    <div class="legend-icon"><div class="legend-ellipse"></div></div>
                    <span>Subnet</span>
                </div>
                <div class="legend-item">
                    <div class="legend-icon"><div class="legend-box"></div></div>
                    <span>NSG</span>
                </div>
                <div class="legend-item">
                    <div class="legend-icon"><div class="legend-triangle"></div></div>
                    <span>ASG</span>
                </div>
                <div class="legend-item">
                    <div class="legend-icon"><div class="legend-star"></div></div>
                    <span>Server/VM</span>
                </div>
                <div class="legend-item">
                    <div class="legend-icon"><div class="legend-dot"></div></div>
                    <span>IP Address</span>
                </div>
            </div>
            <div class="zoom-controls">
                <button class="zoom-btn" onclick="zoomIn()" title="Zoom In">+</button>
                <button class="zoom-btn" onclick="zoomOut()" title="Zoom Out">−</button>
                <button class="zoom-btn" onclick="fitGraph()" title="Fit to View">⊡</button>
                <button class="zoom-btn" onclick="resetView()" title="Reset View">↺</button>
            </div>
            <script>
                var currentScale = 1.0;
                function zoomIn() {
                    currentScale *= 1.3;
                    network.moveTo({scale: currentScale});
                }
                function zoomOut() {
                    currentScale *= 0.7;
                    network.moveTo({scale: currentScale});
                }
                function fitGraph() {
                    network.fit({animation: true});
                    currentScale = network.getScale();
                }
                function resetView() {
                    currentScale = 1.0;
                    network.moveTo({scale: 1.0, position: {x: 0, y: 0}, animation: true});
                }
            </script>
            '''
            
            # Insert legend and zoom controls before closing body tag
            html = html.replace('</body>', legend_and_controls + '</body>')
            
            # Write with explicit UTF-8 encoding to handle special characters
            temp_path = tempfile.mktemp(suffix='.html')
            with open(temp_path, 'w', encoding='utf-8') as f:
                f.write(html)
            
            # Read back
            with open(temp_path, 'r', encoding='utf-8') as html_file:
                html = html_file.read()
            
            try:
                os.unlink(temp_path)  # Clean up temp file
            except:
                pass
            
            if not html or len(html) < 100:
                return None, f"Generated HTML too short ({len(html) if html else 0} chars)"
            
            return html, None
        except Exception as e:
            # If generate_html fails, try alternative approach
            return None, f"HTML generation error: {str(e)}"
        
    except Exception as e:
        import traceback
        return None, f"Error: {str(e)}\n{traceback.format_exc()}"


def render_graph_visualization(rule_ids: list, graph: NSGGraph) -> str:
    """
    Create an interactive graph visualization using pyvis.
    Returns HTML string to embed in Streamlit.
    Shows full hierarchy: Subscription -> RG -> VNet -> Subnet -> NSG -> Rule -> ASG -> VM -> IP
    """
    if not rule_ids or graph is None:
        return None
    
    # Get subgraph for the retrieved rules
    subgraph = graph.get_subgraph_for_rules(rule_ids)
    
    if subgraph.number_of_nodes() == 0:
        return None
    
    # Create pyvis network - use notebook=True for proper Streamlit embedding
    net = Network(
        height="500px",
        width="100%",
        bgcolor="#ffffff",
        font_color="#333333",
        directed=True,
        notebook=True,
        cdn_resources='in_line'
    )
    
    # Configure physics - simpler config for faster rendering
    net.set_options("""
    {
        "nodes": {
            "font": {"size": 12}
        },
        "edges": {
            "arrows": {"to": {"enabled": true, "scaleFactor": 0.5}},
            "smooth": {"type": "continuous"}
        },
        "physics": {
            "enabled": true,
            "solver": "forceAtlas2Based",
            "forceAtlas2Based": {
                "gravitationalConstant": -100,
                "centralGravity": 0.01,
                "springLength": 150,
                "springConstant": 0.08
            },
            "stabilization": {"iterations": 100, "fit": true}
        },
        "interaction": {
            "hover": true,
            "tooltipDelay": 100,
            "zoomView": true,
            "dragView": true
        }
    }
    """)
    
    # Color scheme for all node types
    colors = {
        "Subscription": "#4CAF50",  # Green
        "ResourceGroup": "#795548", # Brown
        "VNet": "#00BCD4",          # Cyan
        "Subnet": "#009688",        # Teal
        "NSG": "#2196F3",           # Blue
        "Rule": "#FF9800",          # Orange
        "ASG": "#9C27B0",           # Purple
        "VM": "#E91E63",            # Pink
        "IP": "#FF5722"             # Deep Orange
    }
    
    shapes = {
        "Subscription": "diamond",
        "ResourceGroup": "square",
        "VNet": "hexagon",
        "Subnet": "ellipse",
        "NSG": "box",
        "Rule": "dot",
        "ASG": "triangle",
        "VM": "star",
        "IP": "dot"
    }
    
    sizes = {
        "Subscription": 30,
        "ResourceGroup": 25,
        "VNet": 25,
        "Subnet": 22,
        "NSG": 25,
        "Rule": 20,
        "ASG": 25,
        "VM": 18,
        "IP": 15
    }
    
    # Add nodes
    for node_id in subgraph.nodes():
        node_data = subgraph.nodes[node_id]
        node_type = node_data.get('node_type', 'Unknown')
        label = node_data.get('label', node_id)
        
        # Build tooltip based on node type
        if node_type == "Subscription":
            title = f"Subscription: {label}"
        elif node_type == "ResourceGroup":
            title = f"Resource Group: {label}"
        elif node_type == "VNet":
            title = f"VNet: {label}"
        elif node_type == "Subnet":
            title = f"Subnet: {label}\nNSG: {node_data.get('nsg_name', 'N/A')}"
        elif node_type == "NSG":
            title = f"NSG: {label}\nVNet: {node_data.get('vnet_name', 'N/A')}\nSubnet: {node_data.get('subnet_name', 'N/A')}"
        elif node_type == "ASG":
            title = f"ASG: {label}\nNSGs: {node_data.get('all_effective_nsgs', 'N/A')}\nNIC Count: {node_data.get('nic_count', 'N/A')}\nServers: {node_data.get('all_servers', 'N/A')[:100]}"
        elif node_type == "VM":
            title = f"Server: {label}\nPrivate IP: {node_data.get('private_ip', 'N/A')}\nNIC: {node_data.get('nic_name', 'N/A')}"
        elif node_type == "IP":
            title = f"IP Address: {label}\nVM: {node_data.get('vm_name', 'N/A')}"
        else:  # Rule
            src_asg = node_data.get('source_asg', '')
            dst_asg = node_data.get('destination_asg', '')
            asg_info = ""
            if src_asg and src_asg != 'None':
                asg_info += f"\nSource ASG: {src_asg}"
            if dst_asg and dst_asg != 'None':
                asg_info += f"\nDest ASG: {dst_asg}"
            title = f"Rule: {label}\nDirection: {node_data.get('direction', 'N/A')}\nAccess: {node_data.get('access', 'N/A')}\nPriority: {node_data.get('priority', 'N/A')}\nProtocol: {node_data.get('protocol', 'N/A')}{asg_info}"
        
        net.add_node(
            node_id,
            label=label[:30] + "..." if len(label) > 30 else label,
            title=title,
            color=colors.get(node_type, "#999999"),
            shape=shapes.get(node_type, "dot"),
            size=sizes.get(node_type, 20)
        )
    
    # Add edges with colored labels based on relationship
    for source, target in subgraph.edges():
        edge_data = subgraph.edges[source, target]
        relationship = edge_data.get('relationship', '')
        # Color edges based on relationship type
        edge_color = "#999999"
        if "ASG" in relationship:
            edge_color = "#9C27B0"  # Purple for ASG relationships
        elif relationship == "HAS_RULE":
            edge_color = "#2196F3"  # Blue
        elif relationship == "HAS_NSG":
            edge_color = "#009688"  # Teal
        elif relationship == "HAS_MEMBER":
            edge_color = "#E91E63"  # Pink
        elif relationship == "HAS_IP":
            edge_color = "#FF5722"  # Deep Orange
        elif relationship == "HAS_RG":
            edge_color = "#795548"  # Brown
        elif relationship == "HAS_VNET":
            edge_color = "#00BCD4"  # Cyan
        elif relationship == "HAS_SUBNET":
            edge_color = "#009688"  # Teal
        elif relationship == "PROTECTS_ASG":
            edge_color = "#673AB7"  # Deep Purple
        net.add_edge(source, target, title=relationship, color=edge_color)
    
    # Generate HTML - handle Unicode properly
    try:
        import os
        # Get the HTML content first
        html = net.generate_html()
        
        # Add legend and zoom controls
        legend_and_controls = '''
        <style>
            .graph-legend {
                position: absolute;
                top: 10px;
                left: 10px;
                z-index: 1000;
                background: rgba(255,255,255,0.95);
                border: 1px solid #ccc;
                border-radius: 8px;
                padding: 12px;
                font-family: Arial, sans-serif;
                font-size: 12px;
                box-shadow: 0 2px 8px rgba(0,0,0,0.15);
            }
            .legend-title {
                font-weight: bold;
                margin-bottom: 8px;
                font-size: 13px;
                color: #333;
            }
            .legend-item {
                display: flex;
                align-items: center;
                margin: 4px 0;
            }
            .legend-icon {
                width: 20px;
                height: 20px;
                margin-right: 8px;
                display: flex;
                align-items: center;
                justify-content: center;
            }
            .legend-diamond {
                width: 12px;
                height: 12px;
                background: #4CAF50;
                transform: rotate(45deg);
            }
            .legend-square {
                width: 12px;
                height: 12px;
                background: #795548;
                border-radius: 2px;
            }
            .legend-hexagon {
                width: 14px;
                height: 14px;
                background: #00BCD4;
                clip-path: polygon(50% 0%, 100% 25%, 100% 75%, 50% 100%, 0% 75%, 0% 25%);
            }
            .legend-ellipse {
                width: 16px;
                height: 10px;
                background: #009688;
                border-radius: 50%;
            }
            .legend-box {
                width: 14px;
                height: 10px;
                background: #2196F3;
                border-radius: 2px;
            }
            .legend-dot-orange {
                width: 10px;
                height: 10px;
                background: #FF9800;
                border-radius: 50%;
            }
            .legend-triangle {
                width: 0;
                height: 0;
                border-left: 7px solid transparent;
                border-right: 7px solid transparent;
                border-bottom: 12px solid #9C27B0;
            }
            .legend-star {
                width: 14px;
                height: 14px;
                background: #E91E63;
                clip-path: polygon(50% 0%, 61% 35%, 98% 35%, 68% 57%, 79% 91%, 50% 70%, 21% 91%, 32% 57%, 2% 35%, 39% 35%);
            }
            .legend-dot-ip {
                width: 10px;
                height: 10px;
                background: #FF5722;
                border-radius: 50%;
            }
            .zoom-controls {
                position: absolute;
                top: 10px;
                right: 10px;
                z-index: 1000;
                display: flex;
                flex-direction: column;
                gap: 5px;
            }
            .zoom-btn {
                width: 36px;
                height: 36px;
                border: 1px solid #ccc;
                border-radius: 4px;
                background: white;
                cursor: pointer;
                font-size: 18px;
                font-weight: bold;
                display: flex;
                align-items: center;
                justify-content: center;
                box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            }
            .zoom-btn:hover {
                background: #f0f0f0;
            }
            .zoom-btn:active {
                background: #e0e0e0;
            }
        </style>
        <div class="graph-legend">
            <div class="legend-title">🌐 Azure Network Topology</div>
            <div class="legend-item">
                <div class="legend-icon"><div class="legend-diamond"></div></div>
                <span>Subscription</span>
            </div>
            <div class="legend-item">
                <div class="legend-icon"><div class="legend-square"></div></div>
                <span>Resource Group</span>
            </div>
            <div class="legend-item">
                <div class="legend-icon"><div class="legend-hexagon"></div></div>
                <span>VNet</span>
            </div>
            <div class="legend-item">
                <div class="legend-icon"><div class="legend-ellipse"></div></div>
                <span>Subnet</span>
            </div>
            <div class="legend-item">
                <div class="legend-icon"><div class="legend-box"></div></div>
                <span>NSG</span>
            </div>
            <div class="legend-item">
                <div class="legend-icon"><div class="legend-dot-orange"></div></div>
                <span>Rule</span>
            </div>
            <div class="legend-item">
                <div class="legend-icon"><div class="legend-triangle"></div></div>
                <span>ASG</span>
            </div>
            <div class="legend-item">
                <div class="legend-icon"><div class="legend-star"></div></div>
                <span>Server/VM</span>
            </div>
            <div class="legend-item">
                <div class="legend-icon"><div class="legend-dot-ip"></div></div>
                <span>IP Address</span>
            </div>
        </div>
        <div class="zoom-controls">
            <button class="zoom-btn" onclick="zoomIn()" title="Zoom In">+</button>
            <button class="zoom-btn" onclick="zoomOut()" title="Zoom Out">−</button>
            <button class="zoom-btn" onclick="fitGraph()" title="Fit to View">⊡</button>
            <button class="zoom-btn" onclick="resetView()" title="Reset View">↺</button>
        </div>
        <script>
            var currentScale = 1.0;
            function zoomIn() {
                currentScale *= 1.3;
                network.moveTo({scale: currentScale});
            }
            function zoomOut() {
                currentScale *= 0.7;
                network.moveTo({scale: currentScale});
            }
            function fitGraph() {
                network.fit({animation: true});
                currentScale = network.getScale();
            }
            function resetView() {
                currentScale = 1.0;
                network.moveTo({scale: 1.0, position: {x: 0, y: 0}, animation: true});
            }
        </script>
        '''
        
        # Insert legend and zoom controls before closing body tag
        html = html.replace('</body>', legend_and_controls + '</body>')
        
        # Write with explicit UTF-8 encoding to handle special characters
        temp_path = tempfile.mktemp(suffix='.html')
        with open(temp_path, 'w', encoding='utf-8') as f:
            f.write(html)
        
        # Read back
        with open(temp_path, 'r', encoding='utf-8') as html_file:
            html = html_file.read()
        
        try:
            os.unlink(temp_path)  # Clean up temp file
        except:
            pass
        
        return html
    except Exception as e:
        print(f"Error generating rule graph HTML: {e}")
        return None


# ==================== Subscription Graph with ASG Support ====================


def main():
    """Main Streamlit application."""
    init_session_state()
    
    # Header
    st.title("🔒 NSG RAG Knowledge Base")
    st.markdown("Semantic search and graph exploration of Azure Network Security Group rules")
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # Data source info
        st.subheader("📁 Data Source")
        st.code(NSG_DATA_DIR, language=None)
        
        # Index management
        st.subheader("🗂️ Index Management")
        
        if st.button("🔄 (Re)build Index", type="primary", use_container_width=True):
            with st.spinner("Building index from NSG + ASG exports..."):
                try:
                    # Clear caches
                    clear_cache()
                    st.session_state.graph = None
                    
                    # Build index with ASG data
                    chunks, _, _ = build_index(NSG_DATA_DIR, include_asg=True)
                    
                    # Build graph
                    st.session_state.graph = build_graph_from_chunks(chunks)
                    st.session_state.index_built = True
                    
                    # Count NSG rules and ASG entries
                    nsg_count = sum(1 for c in chunks if c.get('metadata', {}).get('type') != 'asg')
                    asg_count = sum(1 for c in chunks if c.get('metadata', {}).get('type') == 'asg')
                    st.success(f"✅ Index built: {nsg_count} NSG rules + {asg_count} ASG entries!")
                except Exception as e:
                    st.error(f"❌ Error building index: {str(e)}")
        
        # Index stats
        if st.session_state.index_built:
            st.subheader("📊 Index Statistics")
            try:
                stats = get_index_stats()
                if 'error' not in stats:
                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("NSG Rules", stats.get('nsg_rules', stats.get('total_rules', 0)))
                        st.metric("NSGs", stats.get('unique_nsgs', 0))
                    with col2:
                        st.metric("ASG Entries", stats.get('asg_entries', 0))
                        st.metric("ASGs", stats.get('unique_asgs', 0))
                    st.metric("Subscriptions", stats.get('unique_subscriptions', 0))
            except Exception:
                pass
        
        # Settings
        st.subheader("🎛️ Search Settings")
        top_k = st.slider("Results to retrieve", min_value=1, max_value=50, value=10)
        
        st.markdown("---")
        st.markdown("""
        **How to use:**
        1. Click 'Rebuild Index' to process NSG data
        2. Enter a question about NSG rules
        3. View AI answer and matching rules
        4. Explore the relationship graph
        """)
    
    # Main content area
    if not st.session_state.index_built:
        st.warning("⚠️ Index not built yet. Click '(Re)build Index' in the sidebar to get started.")
        
        # Show available subscriptions
        folder_subs = get_subscriptions_from_folder()
        if folder_subs:
            st.info(f"Found {len(folder_subs)} subscription folders ready for indexing")
            with st.expander("View Available Subscriptions"):
                df = pd.DataFrame(folder_subs)
                df = df[['name', 'file_count', 'csv_count', 'json_count']]
                df.columns = ['Subscription', 'Total Files', 'CSV Files', 'JSON Files']
                st.dataframe(df, use_container_width=True, hide_index=True)
        return
    
    # Create tabs for different views
    tab1, tab2, tab3, tab4 = st.tabs(["💬 Chat", "🔍 Search", "📊 Browse", "🛠️ Rule Manager"])
    
    with tab1:
        st.subheader("💬 Ask Questions About NSG Rules")
        
        # Subscription filter for chat
        indexed_subs = get_indexed_subscriptions()
        if indexed_subs:
            with st.expander("🔍 Filter by Subscription", expanded=False):
                sub_names = [s['name'] for s in indexed_subs]
                selected = st.multiselect(
                    "Select subscriptions (leave empty for all):",
                    options=sub_names,
                    default=st.session_state.selected_subscriptions
                )
                st.session_state.selected_subscriptions = selected
        
        # Display chat history
        for msg in st.session_state.chat_history:
            if msg['role'] == 'user':
                st.chat_message("user").write(msg['content'])
            else:
                st.chat_message("assistant").write(msg['content'])
        
        # Chat input
        if prompt := st.chat_input("Ask about NSG rules (e.g., 'What deny rules exist?')"):
            st.session_state.chat_history.append({"role": "user", "content": prompt})
            st.chat_message("user").write(prompt)
            
            with st.spinner("Searching and generating answer..."):
                try:
                    result = answer(prompt, top_k=10)
                    
                    if st.session_state.selected_subscriptions:
                        result['retrieved_chunks'] = filter_results_by_subscription(
                            result['retrieved_chunks'],
                            st.session_state.selected_subscriptions
                        )
                    
                    response = result['answer']
                    if result['retrieved_chunks']:
                        response += "\n\n**Relevant Rules Found:**\n"
                        for i, chunk in enumerate(result['retrieved_chunks'][:5], 1):
                            meta = chunk['metadata']
                            response += f"\n{i}. **{meta.get('rule_name', 'N/A')}** ({meta.get('nsg_name', 'N/A')}) - {meta.get('direction', '')} {meta.get('access', '')}"
                    
                    st.session_state.chat_history.append({"role": "assistant", "content": response})
                    st.session_state.last_results = result
                    st.chat_message("assistant").write(response)
                    
                except Exception as e:
                    error_msg = f"Error: {str(e)}"
                    st.session_state.chat_history.append({"role": "assistant", "content": error_msg})
                    st.chat_message("assistant").write(error_msg)
            
            st.rerun()
        
        # Show graph if we have results
        if st.session_state.last_results and st.session_state.last_results.get('retrieved_chunks'):
            with st.expander("🔗 View Relationship Graph", expanded=False):
                graph = load_graph_if_needed()
                if graph:
                    rule_ids = [chunk['id'] for chunk in st.session_state.last_results['retrieved_chunks']]
                    html = render_graph_visualization(rule_ids, graph)
                    if html:
                        st.components.v1.html(html, height=550, scrolling=True)
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.markdown("🟢 **Subscription**")
                        with col2:
                            st.markdown("🔵 **NSG**")
                        with col3:
                            st.markdown("🟠 **Rule**")
        
        # Clear chat button
        if st.session_state.chat_history:
            if st.button("🗑️ Clear Chat History"):
                st.session_state.chat_history = []
                st.session_state.last_results = None
                st.rerun()
    
    with tab2:
        st.subheader("🔍 Advanced Search")
        
        # Subscription selection with Select All
        indexed_subs = get_indexed_subscriptions()
        if indexed_subs:
            sub_names = sorted([s['name'] for s in indexed_subs])
            
            st.markdown("#### 📂 Subscription Filter")
            col_sel1, col_sel2 = st.columns([1, 3])
            
            with col_sel1:
                select_all = st.checkbox("Select All Subscriptions", value=len(st.session_state.search_selected_subs) == len(sub_names))
            
            with col_sel2:
                if select_all:
                    st.session_state.search_selected_subs = sub_names
                    selected_subs = st.multiselect(
                        "Selected subscriptions:",
                        options=sub_names,
                        default=sub_names,
                        key="search_subs_multi"
                    )
                else:
                    selected_subs = st.multiselect(
                        "Select subscriptions (leave empty for all):",
                        options=sub_names,
                        default=st.session_state.search_selected_subs,
                        key="search_subs_multi_partial"
                    )
                    st.session_state.search_selected_subs = selected_subs
            
            # Show subscription overview graph
            st.markdown("---")
            graph_col1, graph_col2 = st.columns(2)
            
            with graph_col1:
                show_all_subs_graph = st.checkbox("📊 Show All Subscriptions Graph", value=False)
            with graph_col2:
                show_selected_subs_graph = st.checkbox("📊 Show Selected Subscriptions Graph", value=False, disabled=not selected_subs)
            
            graph = load_graph_if_needed()
            
            if show_all_subs_graph and graph:
                st.subheader("🌐 All Subscriptions Overview")
                st.caption(f"Showing all {len(sub_names)} subscriptions and their NSGs")
                html, error = render_subscription_graph(graph, selected_subscriptions=None)
                if html:
                    st.components.v1.html(html, height=650, scrolling=True)
                    with st.expander("📋 Legend"):
                        col1, col2 = st.columns(2)
                        with col1:
                            st.markdown("🟢 **Subscription** (diamond)")
                        with col2:
                            st.markdown("🔵 **NSG** (box)")
                else:
                    st.error(f"Graph generation failed: {error}")
            
            if show_selected_subs_graph and selected_subs and graph:
                st.subheader(f"🎯 Selected Subscriptions ({len(selected_subs)})")
                st.caption(f"Showing {len(selected_subs)} selected subscription(s) and their NSGs")
                
                html, error = render_subscription_graph(graph, selected_subscriptions=selected_subs)
                if html:
                    st.components.v1.html(html, height=650, scrolling=True)
                    with st.expander("📋 Legend"):
                        col1, col2 = st.columns(2)
                        with col1:
                            st.markdown("🟢 **Subscription** (diamond)")
                        with col2:
                            st.markdown("🔵 **NSG** (box)")
                else:
                    st.error(f"Graph generation failed: {error}")
        
        st.markdown("---")
        st.markdown("#### 🔎 Search Query")
        
        query = st.text_area(
            "Enter your search query:",
            placeholder="Example: Show me all rules that allow SSH traffic from the internet",
            height=100
        )
        
        col1, col2, col3 = st.columns([1, 1, 4])
        with col1:
            search_button = st.button("🔎 Search", type="primary")
        with col2:
            show_graph = st.checkbox("Show Results Graph", value=True)
        
        if search_button and query:
            with st.spinner("Searching..."):
                try:
                    result = answer(query, top_k=top_k)
                    
                    # Filter by selected subscriptions
                    if st.session_state.search_selected_subs:
                        result['retrieved_chunks'] = filter_results_by_subscription(
                            result['retrieved_chunks'],
                            st.session_state.search_selected_subs
                        )
                    
                    st.session_state.last_results = result
                    
                    st.subheader("💡 Answer")
                    st.markdown(result['answer'])
                    
                    if result['retrieved_chunks']:
                        st.subheader(f"📋 Matching Rules ({len(result['retrieved_chunks'])} results)")
                        
                        rows = []
                        for chunk in result['retrieved_chunks']:
                            meta = chunk['metadata']
                            rows.append({
                                "Score": f"{chunk['score']:.4f}",
                                "Rule": meta.get('rule_name', 'N/A'),
                                "NSG": meta.get('nsg_name', 'N/A'),
                                "Subscription": meta.get('subscription_name', 'N/A'),
                                "Direction": meta.get('direction', 'N/A'),
                                "Access": meta.get('access', 'N/A'),
                                "Priority": meta.get('priority', 'N/A'),
                                "Protocol": meta.get('protocol', 'N/A'),
                                "Dest Port": meta.get('destination_port_range', '*'),
                            })
                        
                        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
                        
                        if show_graph:
                            graph = load_graph_if_needed()
                            if graph:
                                rule_ids = [chunk['id'] for chunk in result['retrieved_chunks']]
                                html = render_graph_visualization(rule_ids, graph)
                                if html:
                                    st.subheader("🔗 Search Results Graph")
                                    st.components.v1.html(html, height=550, scrolling=True)
                                    with st.expander("📋 Legend"):
                                        col1, col2, col3 = st.columns(3)
                                        with col1:
                                            st.markdown("🟢 **Subscription**")
                                        with col2:
                                            st.markdown("🔵 **NSG**")
                                        with col3:
                                            st.markdown("🟠 **Rule**")
                    else:
                        st.info("No matching rules found for the selected subscriptions.")
                    
                except Exception as e:
                    st.error(f"Error: {str(e)}")
    
    with tab3:
        st.subheader("📊 Browse NSG Data")
        
        indexed_subs = get_indexed_subscriptions()
        
        if indexed_subs:
            st.info(f"📁 {len(indexed_subs)} subscriptions indexed with {sum(s['rule_count'] for s in indexed_subs)} total rules")
            
            selected_sub = st.selectbox(
                "Select a subscription to browse:",
                options=["All"] + [s['name'] for s in indexed_subs]
            )
            
            try:
                with open(CHUNKS_PATH, 'r', encoding='utf-8') as f:
                    all_chunks = json.load(f)
                
                if selected_sub != "All":
                    chunks = [c for c in all_chunks if c['metadata'].get('subscription_name') == selected_sub]
                else:
                    chunks = all_chunks
                
                st.caption(f"Showing {len(chunks)} rules")
                
                # Filters
                nsgs = sorted(set(c['metadata'].get('nsg_name', '') for c in chunks))
                selected_nsg = st.selectbox("Filter by NSG:", options=["All"] + nsgs)
                
                if selected_nsg != "All":
                    chunks = [c for c in chunks if c['metadata'].get('nsg_name') == selected_nsg]
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    direction_filter = st.selectbox("Direction:", ["All", "Inbound", "Outbound"])
                with col2:
                    access_filter = st.selectbox("Access:", ["All", "Allow", "Deny"])
                with col3:
                    protocol_filter = st.selectbox("Protocol:", ["All", "TCP", "UDP", "*"])
                
                if direction_filter != "All":
                    chunks = [c for c in chunks if c['metadata'].get('direction') == direction_filter]
                if access_filter != "All":
                    chunks = [c for c in chunks if c['metadata'].get('access') == access_filter]
                if protocol_filter != "All":
                    chunks = [c for c in chunks if c['metadata'].get('protocol') == protocol_filter]
                
                if chunks:
                    rows = []
                    for chunk in chunks[:500]:
                        meta = chunk['metadata']
                        rows.append({
                            "Rule": meta.get('rule_name', 'N/A'),
                            "NSG": meta.get('nsg_name', 'N/A'),
                            "Subscription": meta.get('subscription_name', 'N/A'),
                            "Direction": meta.get('direction', 'N/A'),
                            "Access": meta.get('access', 'N/A'),
                            "Priority": meta.get('priority', 'N/A'),
                            "Protocol": meta.get('protocol', 'N/A'),
                            "Source": meta.get('source', '*'),
                            "Dest Port": meta.get('destination_port_range', '*'),
                            "Description": meta.get('description', '')[:50]
                        })
                    
                    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
                    
                    if len(chunks) > 500:
                        st.caption(f"Showing first 500 of {len(chunks)} rules")
                else:
                    st.info("No rules match the current filters")
                
            except Exception as e:
                st.error(f"Error loading data: {str(e)}")
        else:
            st.info("No indexed data available. Please build the index first.")
    
    # ==================== Rule Manager Tab ====================
    with tab4:
        st.subheader("🛠️ NSG Rule Manager")
        st.markdown("Analyze, validate, and get recommendations for NSG rules. Rules with priority **3000-4096 are ignored** (Azure default rules).")
        
        # Load chunks for analysis
        try:
            with open(CHUNKS_PATH, 'r', encoding='utf-8') as f:
                all_chunks = json.load(f)
        except:
            all_chunks = []
            st.warning("No indexed data available. Please build the index first.")
        
        if all_chunks:
            # Create sub-tabs for different modes
            rule_tab1, rule_tab2 = st.tabs(["📝 Manual Rule Input", "💬 Natural Language Request"])
            
            with rule_tab1:
                st.markdown("#### Define Rule Criteria")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    # Get unique subscriptions and NSGs
                    subscriptions = sorted(set(c['metadata'].get('subscription_name', '') for c in all_chunks if c['metadata'].get('subscription_name')))
                    
                    rule_subscription = st.selectbox(
                        "Subscription (optional):",
                        options=["All Subscriptions"] + subscriptions,
                        key="rule_subscription"
                    )
                    
                    if rule_subscription != "All Subscriptions":
                        nsgs_in_sub = sorted(set(c['metadata'].get('nsg_name', '') for c in all_chunks 
                                                  if c['metadata'].get('subscription_name') == rule_subscription and c['metadata'].get('nsg_name')))
                    else:
                        nsgs_in_sub = sorted(set(c['metadata'].get('nsg_name', '') for c in all_chunks if c['metadata'].get('nsg_name')))
                    
                    rule_nsg = st.selectbox(
                        "Target NSG (optional):",
                        options=["Any NSG"] + nsgs_in_sub,
                        key="rule_nsg"
                    )
                    
                    rule_direction = st.selectbox(
                        "Direction:",
                        options=["Inbound", "Outbound"],
                        key="rule_direction"
                    )
                    
                    rule_access = st.selectbox(
                        "Access:",
                        options=["Allow", "Deny"],
                        key="rule_access"
                    )
                
                with col2:
                    rule_protocol = st.selectbox(
                        "Protocol:",
                        options=["*", "TCP", "UDP", "ICMP"],
                        key="rule_protocol"
                    )
                    
                    rule_source = st.text_input(
                        "Source Address:",
                        value="*",
                        placeholder="e.g., *, 10.0.0.0/8, Internet, VirtualNetwork",
                        key="rule_source"
                    )
                    
                    rule_source_port = st.text_input(
                        "Source Port:",
                        value="*",
                        placeholder="e.g., *, 80, 443, 1024-65535",
                        key="rule_source_port"
                    )
                    
                    rule_dest = st.text_input(
                        "Destination Address:",
                        value="*",
                        placeholder="e.g., *, 10.0.0.0/8, VirtualNetwork",
                        key="rule_dest"
                    )
                    
                    rule_dest_port = st.text_input(
                        "Destination Port:",
                        value="*",
                        placeholder="e.g., *, 22, 80, 443, 3389, 80-443",
                        key="rule_dest_port"
                    )
                
                rule_description = st.text_input(
                    "Rule Description (optional):",
                    placeholder="e.g., Allow SSH from jump server",
                    key="rule_description"
                )
                
                analyze_btn = st.button("🔍 Analyze Rule", type="primary", key="analyze_manual")
                
                if analyze_btn:
                    # Build criteria
                    criteria = {
                        'direction': rule_direction,
                        'protocol': rule_protocol,
                        'source': rule_source,
                        'source_port': rule_source_port,
                        'destination': rule_dest,
                        'destination_port': rule_dest_port,
                        'access': rule_access,
                        'description': rule_description
                    }
                    
                    if rule_subscription != "All Subscriptions":
                        criteria['subscription'] = rule_subscription
                    if rule_nsg != "Any NSG":
                        criteria['nsg_name'] = rule_nsg
                    
                    # Perform analysis
                    analysis = analyze_rule_request(all_chunks, criteria)
                    
                    # Display results
                    st.markdown("---")
                    st.markdown("### 📊 Analysis Results")
                    
                    # Recommendation badge
                    rec = analysis['recommendation']
                    if rec == 'EXISTS':
                        st.success(f"✅ **RULE EXISTS** - {analysis['recommendation_details']}")
                    elif rec == 'CONFLICT':
                        st.warning(f"⚠️ **CONFLICT DETECTED** - {analysis['recommendation_details']}")
                    elif rec == 'UPDATE':
                        st.info(f"🔄 **UPDATE RECOMMENDED** - {analysis['recommendation_details']}")
                    else:  # CREATE
                        st.success(f"➕ **NEW RULE RECOMMENDED** - {analysis['recommendation_details']}")
                    
                    # Show matching rules
                    if analysis['exact_matches']:
                        st.markdown("#### ✅ Exact Matches (Rule Already Exists)")
                        rows = []
                        for match in analysis['exact_matches'][:5]:
                            meta = match['chunk']['metadata']
                            rows.append({
                                "Rule": meta.get('rule_name', 'N/A'),
                                "NSG": meta.get('nsg_name', 'N/A'),
                                "Subscription": meta.get('subscription_name', 'N/A'),
                                "Priority": meta.get('priority', 'N/A'),
                                "Direction": meta.get('direction', 'N/A'),
                                "Access": meta.get('access', 'N/A'),
                                "Protocol": meta.get('protocol', 'N/A'),
                                "Source": meta.get('source', '*'),
                                "Dest Port": meta.get('destination_port_range', '*'),
                                "Match Score": f"{match['score']}/5"
                            })
                        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
                    
                    if analysis['conflicts']:
                        st.markdown("#### ⚠️ Conflicting Rules (Different Access)")
                        rows = []
                        for match in analysis['conflicts'][:5]:
                            meta = match['chunk']['metadata']
                            rows.append({
                                "Rule": meta.get('rule_name', 'N/A'),
                                "NSG": meta.get('nsg_name', 'N/A'),
                                "Subscription": meta.get('subscription_name', 'N/A'),
                                "Priority": meta.get('priority', 'N/A'),
                                "Direction": meta.get('direction', 'N/A'),
                                "Access": meta.get('access', 'N/A'),
                                "Protocol": meta.get('protocol', 'N/A'),
                                "Source": meta.get('source', '*'),
                                "Dest Port": meta.get('destination_port_range', '*'),
                                "Match Score": f"{match['score']}/5"
                            })
                        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
                    
                    if analysis['similar_rules']:
                        st.markdown("#### 🔄 Similar Rules (Consider Updating)")
                        rows = []
                        for match in analysis['similar_rules'][:5]:
                            meta = match['chunk']['metadata']
                            rows.append({
                                "Rule": meta.get('rule_name', 'N/A'),
                                "NSG": meta.get('nsg_name', 'N/A'),
                                "Subscription": meta.get('subscription_name', 'N/A'),
                                "Priority": meta.get('priority', 'N/A'),
                                "Direction": meta.get('direction', 'N/A'),
                                "Access": meta.get('access', 'N/A'),
                                "Protocol": meta.get('protocol', 'N/A'),
                                "Source": meta.get('source', '*'),
                                "Dest Port": meta.get('destination_port_range', '*'),
                                "Match Score": f"{match['score']}/5"
                            })
                        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
                    
                    # API Call Generation
                    if rec in ['CREATE', 'UPDATE']:
                        st.markdown("---")
                        st.markdown("### 🔧 API Call Details")
                        
                        # Get suggested priority
                        target_nsg = rule_nsg if rule_nsg != "Any NSG" else "{nsg-name}"
                        suggested_priority = None
                        if rule_nsg != "Any NSG":
                            suggested_priority = get_next_available_priority(all_chunks, rule_nsg, rule_direction)
                        
                        if suggested_priority:
                            st.info(f"💡 Suggested Priority: **{suggested_priority}** (next available in {rule_nsg})")
                        
                        col1, col2 = st.columns(2)
                        with col1:
                            custom_priority = st.number_input(
                                "Priority:",
                                min_value=100,
                                max_value=2999,
                                value=suggested_priority or 100,
                                step=10,
                                key="custom_priority"
                            )
                        with col2:
                            custom_rule_name = st.text_input(
                                "Rule Name:",
                                value=f"Custom-{rule_direction}-{rule_protocol}-{rule_dest_port}",
                                key="custom_rule_name"
                            )
                        
                        # Get resource group if NSG is selected
                        resource_group = "{resource-group}"
                        if rule_nsg != "Any NSG":
                            for c in all_chunks:
                                if c['metadata'].get('nsg_name') == rule_nsg:
                                    resource_group = c['metadata'].get('resource_group', '{resource-group}')
                                    break
                        
                        api_criteria = criteria.copy()
                        api_criteria['subscription'] = rule_subscription if rule_subscription != "All Subscriptions" else "{subscription-id}"
                        api_criteria['nsg_name'] = target_nsg
                        api_criteria['resource_group'] = resource_group
                        
                        api_call = generate_api_call(api_criteria, rec, custom_priority, custom_rule_name)
                        
                        api_format = st.selectbox(
                            "Select API Format:",
                            options=["REST API", "PowerShell", "Azure CLI"],
                            key="api_format"
                        )
                        
                        if api_format == "REST API":
                            st.markdown(f"**Method:** `{api_call['method']}`")
                            st.markdown(f"**URL:** `{api_call['url']}`")
                            st.markdown("**Headers:**")
                            st.code(json.dumps(api_call['headers'], indent=2), language="json")
                            st.markdown("**Request Body:**")
                            st.code(json.dumps(api_call['body'], indent=2), language="json")
                        elif api_format == "PowerShell":
                            st.code(api_call['powershell'], language="powershell")
                        else:  # Azure CLI
                            st.code(api_call['azure_cli'], language="bash")
            
            with rule_tab2:
                st.markdown("#### 📝 Batch Rule Request (Natural Language)")
                st.markdown("""
                Enter multiple rule requests - one per line. The system will:
                1. Parse each rule request
                2. Check if rules already exist (exact port/direction/access match required)
                3. Consolidate and show **only rules that need to be implemented**
                4. Provide ready-to-use API calls with auto-assigned priorities
                """)
                
                # Sample data button
                # Initialize session state for the text area
                if 'nl_rule_input' not in st.session_state:
                    st.session_state['nl_rule_input'] = ""
                
                if st.button("📋 Load Sample Test Data", key="load_sample"):
                    st.session_state['nl_rule_input'] = """source 172.25.228.128/25 destination 156.81.232.233,156.81.232.234 port is 636 outbound rule
source 30.201.22.63 destination 30.25.212.22 port is 5050 inbound
Allow inbound HTTPS port 443 from Internet to VirtualNetwork
Block outbound SMTP port 25 from VirtualNetwork to Internet
Allow inbound TCP port 8080 from 10.1.0.0/16 to 10.2.0.0/16
Allow inbound SQL port 1433 from 10.0.0.0/8 to 10.5.0.0/24
Deny inbound SSH from Internet to VirtualNetwork
Allow outbound port 443 from 10.0.0.0/8 to Internet"""
                    st.rerun()
                
                nl_request = st.text_area(
                    "Rule Requests (one per line):",
                    value=st.session_state['nl_rule_input'],
                    placeholder="""Enter rules in any of these formats:

Format 1 - Structured:
source 172.25.228.128/25 destination 156.81.232.233,156.81.232.234 port is 636 outbound

Format 2 - Natural language:
Allow inbound SSH port 22 from 10.0.0.0/8 to 10.1.0.0/16

Format 3 - Simple:
source 30.201.22.63 destination 30.25.212.22 port 5050

Notes:
- Always specify source AND destination (avoid using *)
- Use CIDR notation: 10.0.0.0/8, 192.168.1.0/24
- Comma-separated IPs supported: 156.81.232.233,156.81.232.234
- Service tags: Internet, VirtualNetwork, AzureCloud""",
                    height=250,
                    key="nl_request_area",
                    on_change=lambda: st.session_state.update({'nl_rule_input': st.session_state['nl_request_area']})
                )
                
                # Subscription and NSG selection for NL request
                st.markdown("##### 🎯 Target Scope")
                col1, col2 = st.columns(2)
                with col1:
                    nl_subscription = st.selectbox(
                        "Target Subscription:",
                        options=["All Subscriptions"] + subscriptions,
                        key="nl_subscription"
                    )
                with col2:
                    if nl_subscription != "All Subscriptions":
                        nl_nsgs = sorted(set(c['metadata'].get('nsg_name', '') for c in all_chunks 
                                            if c['metadata'].get('subscription_name') == nl_subscription and c['metadata'].get('nsg_name')))
                    else:
                        nl_nsgs = []
                    
                    nl_nsg = st.selectbox(
                        "Target NSG:",
                        options=["Any NSG"] + nl_nsgs,
                        key="nl_nsg"
                    )
                
                analyze_nl_btn = st.button("🔍 Analyze All Rules", type="primary", key="analyze_nl")
                
                if analyze_nl_btn and nl_request:
                    with st.spinner("Analyzing rules..."):
                        # Parse multiple rules
                        parsed_rules = parse_multiple_rules(nl_request)
                        
                        if not parsed_rules:
                            st.warning("No valid rule requests found. Please check your input format.")
                        else:
                            st.markdown("---")
                            
                            # Show parsed rules count
                            st.info(f"📋 Parsed **{len(parsed_rules)}** rule request(s) from your input")
                            
                            # Show what was parsed as JSON
                            with st.expander("📝 View Parsed Rules (JSON)", expanded=True):
                                # Create clean JSON output
                                parsed_json = []
                                for idx, rule in enumerate(parsed_rules, 1):
                                    parsed_json.append({
                                        "rule_number": idx,
                                        "original_request": rule.get('original_request', 'N/A'),
                                        "parsed": {
                                            "direction": rule.get('direction', 'Inbound'),
                                            "access": rule.get('access', 'Allow'),
                                            "protocol": rule.get('protocol', '*'),
                                            "source": rule.get('source', '*'),
                                            "destination": rule.get('destination', '*'),
                                            "destination_port": rule.get('destination_port', '*')
                                        }
                                    })
                                st.code(json.dumps(parsed_json, indent=2), language="json")
                            
                            # Analyze all rules
                            sub_filter = nl_subscription if nl_subscription != "All Subscriptions" else None
                            nsg_filter = nl_nsg if nl_nsg != "Any NSG" else None
                            
                            results = analyze_multiple_rules(all_chunks, parsed_rules, sub_filter, nsg_filter)
                            
                            # Summary metrics
                            st.markdown("### 📊 Analysis Summary")
                            col1, col2, col3, col4 = st.columns(4)
                            col1.metric("✅ Already Exist", len(results['rules_existing']), help="Rules that already exist - no action needed")
                            col2.metric("➕ To Create", len(results['rules_to_create']), help="New rules that need to be implemented")
                            col3.metric("⚠️ Conflicts", len(results['rules_conflict']), help="Rules with conflicting access (Allow vs Deny)")
                            col4.metric("🔄 To Update", len(results['rules_update']), help="Similar rules exist - consider updating")
                            
                            # Show existing rules (skipped)
                            if results['rules_existing']:
                                st.markdown("---")
                                st.markdown("### ✅ Rules Already Existing (No Action Needed)")
                                rows = []
                                for analysis in results['rules_existing']:
                                    criteria = analysis['criteria']
                                    if analysis['exact_matches']:
                                        existing = analysis['exact_matches'][0]['chunk']['metadata']
                                        rows.append({
                                            "Request": criteria.get('original_request', 'N/A')[:50],
                                            "Existing Rule": existing.get('rule_name', 'N/A'),
                                            "NSG": existing.get('nsg_name', 'N/A'),
                                            "Priority": existing.get('priority', 'N/A'),
                                            "Status": "✅ Exists"
                                        })
                                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
                            
                            # Show conflicts
                            if results['rules_conflict']:
                                st.markdown("---")
                                st.markdown("### ⚠️ Conflicting Rules (Review Required)")
                                for analysis in results['rules_conflict']:
                                    criteria = analysis['criteria']
                                    st.warning(f"**Request:** {criteria.get('original_request', 'N/A')}")
                                    if analysis['conflicts']:
                                        conflict_rule = analysis['conflicts'][0]['chunk']['metadata']
                                        st.caption(f"Conflicts with: **{conflict_rule.get('rule_name')}** (Access: {conflict_rule.get('access')}) in NSG: {conflict_rule.get('nsg_name')}")
                            
                            # MAIN: Implementation Summary for rules to create
                            if results['rules_to_create']:
                                st.markdown("---")
                                st.markdown("### 🚀 Implementation Required")
                                st.success(f"**{len(results['rules_to_create'])} rule(s)** need to be created")
                                
                                # Get resource group
                                resource_group = "{resource-group}"
                                if nsg_filter:
                                    for c in all_chunks:
                                        if c['metadata'].get('nsg_name') == nsg_filter:
                                            resource_group = c['metadata'].get('resource_group', '{resource-group}')
                                            break
                                
                                # Generate implementation rules with priorities
                                impl_rules = generate_implementation_summary(
                                    results, 
                                    all_chunks,
                                    nsg_name=nsg_filter,
                                    subscription=sub_filter,
                                    resource_group=resource_group
                                )
                                
                                # Show implementation table
                                st.markdown("#### 📋 Rules to Implement")
                                impl_rows = []
                                for rule in impl_rules:
                                    impl_rows.append({
                                        "Rule Name": rule['rule_name'],
                                        "Direction": rule['direction'],
                                        "Access": rule['access'],
                                        "Protocol": rule['protocol'],
                                        "Source": rule['source'],
                                        "Destination": rule['destination'],
                                        "Dest Port": rule['destination_port'],
                                        "Priority": rule['priority'],
                                        "NSG": rule['nsg_name']
                                    })
                                
                                st.dataframe(pd.DataFrame(impl_rows), use_container_width=True, hide_index=True)
                                
                                # Download as CSV
                                csv_data = pd.DataFrame(impl_rows).to_csv(index=False)
                                st.download_button(
                                    label="📥 Download Implementation List (CSV)",
                                    data=csv_data,
                                    file_name="nsg_rules_to_implement.csv",
                                    mime="text/csv"
                                )
                                
                                # API Calls
                                st.markdown("---")
                                st.markdown("### 🔧 Ready-to-Use API Commands")
                                
                                api_format = st.selectbox(
                                    "Select Format:",
                                    options=["Azure CLI", "PowerShell", "JSON (REST API)"],
                                    key="batch_api_format"
                                )
                                
                                if api_format == "Azure CLI":
                                    code = generate_batch_api_calls(impl_rules, 'azure_cli')
                                    st.code(code, language="bash")
                                elif api_format == "PowerShell":
                                    code = generate_batch_api_calls(impl_rules, 'powershell')
                                    st.code(code, language="powershell")
                                else:
                                    code = generate_batch_api_calls(impl_rules, 'json')
                                    st.code(code, language="json")
                                
                                # Download script
                                ext = ".sh" if api_format == "Azure CLI" else (".ps1" if api_format == "PowerShell" else ".json")
                                st.download_button(
                                    label=f"📥 Download Script ({ext})",
                                    data=code,
                                    file_name=f"nsg_rules_implementation{ext}",
                                    mime="text/plain"
                                )
                            
                            elif not results['rules_existing'] and not results['rules_conflict']:
                                st.info("No new rules to implement. All requested rules may already exist or couldn't be parsed.")
            
            # Standards Information
            st.markdown("---")
            st.markdown("### 📏 NSG Standards Reference")
            with st.expander("View NSG Best Practices & Standards"):
                st.markdown("""
                **Priority Ranges:**
                - **100-999**: High priority custom rules (most restrictive)
                - **1000-2999**: Standard custom rules
                - **3000-4096**: Azure default rules (**Ignored in analysis**)
                
                ---
                
                ### ⚠️ CRITICAL: Source & Destination Requirements
                
                **NEVER use wildcard (*) for Source or Destination addresses!**
                
                Always specify explicit addresses using:
                - **CIDR notation**: 10.0.0.0/8, 192.168.1.0/24, 10.1.2.3/32
                - **Service Tags**: Internet, VirtualNetwork, AzureCloud
                - **Specific IPs**: 192.168.1.100
                
                ---
                
                **Best Practices:**
                - ✅ Use descriptive rule names (e.g., Allow-SSH-FromJumpServer)
                - ✅ Always specify Source AND Destination explicitly
                - ✅ Use CIDR ranges instead of wildcards
                - ✅ Document the purpose in the description field
                - ✅ Prefer deny rules at lower priority numbers
                - ✅ Review rules regularly and remove unused ones
                - ❌ **NEVER** use wildcard for source or destination addresses
                - ❌ Avoid overly permissive rules
                
                ---
                
                **Common Ports:**
                | Service | Port | Protocol |
                |---------|------|----------|
                | SSH | 22 | TCP |
                | RDP | 3389 | TCP |
                | HTTP | 80 | TCP |
                | HTTPS | 443 | TCP |
                | SQL Server | 1433 | TCP |
                | MySQL | 3306 | TCP |
                | PostgreSQL | 5432 | TCP |
                | Telnet | 23 | TCP |
                | DNS | 53 | UDP |
                | SMTP | 25 | TCP |
                | FTP | 21 | TCP |
                
                ---
                
                **Service Tags (use instead of wildcard):**
                | Tag | Description |
                |-----|-------------|
                | Internet | All public IP addresses outside Azure |
                | VirtualNetwork | Virtual network address space + peered VNets |
                | AzureLoadBalancer | Azure infrastructure load balancer |
                | AzureCloud | All Azure datacenter public IPs |
                | AzureTrafficManager | Azure Traffic Manager probe IPs |
                | Storage | Azure Storage service IPs |
                | Sql | Azure SQL Database service IPs |
                | AzureKeyVault | Azure Key Vault service IPs |
                
                ---
                
                **Input Format Examples:**
                
                ✅ Allow inbound HTTPS from 10.0.0.0/8 to VirtualNetwork
                
                ✅ Block outbound SMTP from VirtualNetwork to Internet
                
                ✅ Allow inbound RDP from 192.168.1.100 to 10.0.1.0/24
                
                ❌ Allow inbound SSH from any (too permissive)
                
                ❌ Block outbound to * (use specific destination)
                """)


if __name__ == "__main__":
    main()
