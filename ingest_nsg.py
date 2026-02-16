"""
ingest_nsg.py - Load NSG CSV/JSON exports and normalize into chunks for RAG.

Each chunk represents one NSG rule with:
- id: unique identifier
- text: human-readable description
- metadata: subscription_id, nsg_name, rule_name, direction, ports, etc.
"""

import os
import json
import hashlib
from pathlib import Path
from typing import List, Dict, Any
import pandas as pd

# Default input folder - update this to match your NSG exports location
NSG_DATA_DIR = r"C:\NSG dump\nsg-exports"
ASG_DATA_DIR = r"C:\NSG dump\asg-reports"

# Column mapping from raw CSV to normalized schema
# Adjust these if your CSV has different column names
COLUMN_MAPPING = {
    "Subscription ID": "subscription_id",
    "Subscription Name": "subscription_name",
    "Resource Group": "resource_group",
    "VNet Name": "vnet_name",
    "Subnet Name": "subnet_name",
    "Subnet Address Range": "subnet_address_range",
    "NSG Name": "nsg_name",
    "Rule Name": "rule_name",
    "Direction": "direction",
    "Priority": "priority",
    "Access": "access",
    "Protocol": "protocol",
    "Source Port": "source_port_range",
    "Destination Port": "destination_port_range",
    "Source Address": "source",
    "Destination Address": "destination",
    "Source ASG": "source_asg",
    "Destination ASG": "destination_asg",
    "Description": "description"
}


def generate_rule_id(row: Dict[str, Any]) -> str:
    """Generate a unique ID for an NSG rule based on its key attributes."""
    key_string = f"{row.get('subscription_id', '')}-{row.get('nsg_name', '')}-{row.get('rule_name', '')}-{row.get('direction', '')}-{row.get('priority', '')}"
    return hashlib.md5(key_string.encode()).hexdigest()[:16]


def create_chunk_text(row: Dict[str, Any]) -> str:
    """
    Create a human-readable text description for an NSG rule.
    This text will be embedded for semantic search.
    """
    rule_name = row.get('rule_name', 'Unknown')
    nsg_name = row.get('nsg_name', 'Unknown')
    subscription_name = row.get('subscription_name', row.get('subscription_id', 'Unknown'))
    direction = row.get('direction', 'Unknown')
    access = row.get('access', 'Unknown')
    protocol = row.get('protocol', '*')
    source = row.get('source', '*')
    source_port = row.get('source_port_range', '*')
    destination = row.get('destination', '*')
    dest_port = row.get('destination_port_range', '*')
    priority = row.get('priority', 'Unknown')
    description = row.get('description', '')
    vnet_name = row.get('vnet_name', '')
    subnet_name = row.get('subnet_name', '')
    source_asg = row.get('source_asg', 'None')
    dest_asg = row.get('destination_asg', 'None')
    
    # Build comprehensive text for semantic search
    text_parts = [
        f"NSG Rule: {rule_name}",
        f"NSG: {nsg_name}",
        f"Subscription: {subscription_name}",
        f"Direction: {direction}",
        f"Access: {access}",
        f"Priority: {priority}",
        f"Protocol: {protocol}",
        f"Source: {source}:{source_port}",
        f"Destination: {destination}:{dest_port}",
    ]
    
    if vnet_name:
        text_parts.append(f"VNet: {vnet_name}")
    if subnet_name:
        text_parts.append(f"Subnet: {subnet_name}")
    if source_asg and source_asg != 'None':
        text_parts.append(f"Source ASG: {source_asg}")
    if dest_asg and dest_asg != 'None':
        text_parts.append(f"Destination ASG: {dest_asg}")
    if description:
        text_parts.append(f"Description: {description}")
    
    return " | ".join(text_parts)


def normalize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize column names to standard schema."""
    # Create a copy
    df = df.copy()
    
    # Rename columns based on mapping
    rename_dict = {}
    for orig_col, new_col in COLUMN_MAPPING.items():
        if orig_col in df.columns:
            rename_dict[orig_col] = new_col
    
    if rename_dict:
        df = df.rename(columns=rename_dict)
    
    # Also handle lowercase versions
    lowercase_mapping = {k.lower().replace(' ', '_'): v for k, v in COLUMN_MAPPING.items()}
    rename_dict_lower = {}
    for col in df.columns:
        col_lower = col.lower().replace(' ', '_')
        if col_lower in lowercase_mapping and col not in COLUMN_MAPPING.values():
            rename_dict_lower[col] = lowercase_mapping[col_lower]
    
    if rename_dict_lower:
        df = df.rename(columns=rename_dict_lower)
    
    return df


def load_csv_file(filepath: Path, subscription_folder: str) -> List[Dict[str, Any]]:
    """Load a single CSV file and return list of normalized rows."""
    try:
        df = pd.read_csv(filepath, encoding='utf-8', keep_default_na=False)
    except UnicodeDecodeError:
        df = pd.read_csv(filepath, encoding='latin-1', keep_default_na=False)
    
    if df.empty:
        return []
    
    # Normalize column names
    df = normalize_dataframe(df)
    
    # If subscription info is missing, use folder name
    if 'subscription_name' not in df.columns or df['subscription_name'].isna().all():
        df['subscription_name'] = subscription_folder
    
    # Fill missing subscription_id if needed
    if 'subscription_id' not in df.columns:
        df['subscription_id'] = subscription_folder
    
    # Convert to list of dicts
    records = df.to_dict('records')
    return records


def load_json_file(filepath: Path, subscription_folder: str) -> List[Dict[str, Any]]:
    """Load a single JSON file and return list of normalized rows."""
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Handle both list and dict with 'rules' key
    if isinstance(data, dict):
        if 'rules' in data:
            records = data['rules']
        else:
            records = [data]
    else:
        records = data
    
    # Normalize each record
    normalized = []
    for record in records:
        norm_record = {}
        for orig_key, new_key in COLUMN_MAPPING.items():
            # Try various key formats
            for k in [orig_key, new_key, orig_key.lower(), orig_key.replace(' ', '_')]:
                if k in record:
                    norm_record[new_key] = record[k]
                    break
        
        # Add subscription info if missing
        if 'subscription_name' not in norm_record or not norm_record.get('subscription_name'):
            norm_record['subscription_name'] = subscription_folder
        if 'subscription_id' not in norm_record:
            norm_record['subscription_id'] = subscription_folder
        
        normalized.append(norm_record)
    
    return normalized


def load_all_nsg_data(data_dir: str = NSG_DATA_DIR) -> List[Dict[str, Any]]:
    """
    Load all NSG data from the specified directory.
    Expects subdirectories per subscription containing CSV/JSON files.
    """
    data_path = Path(data_dir)
    all_records = []
    
    if not data_path.exists():
        print(f"Warning: Data directory {data_dir} does not exist")
        return []
    
    # Iterate through subscription folders
    for sub_folder in data_path.iterdir():
        if sub_folder.is_dir():
            subscription_name = sub_folder.name
            print(f"Processing subscription: {subscription_name}")
            
            # Process CSV files
            for csv_file in sub_folder.glob("*.csv"):
                try:
                    records = load_csv_file(csv_file, subscription_name)
                    all_records.extend(records)
                except Exception as e:
                    print(f"  Error loading {csv_file.name}: {e}")
            
            # Process JSON files
            for json_file in sub_folder.glob("*.json"):
                try:
                    records = load_json_file(json_file, subscription_name)
                    all_records.extend(records)
                except Exception as e:
                    print(f"  Error loading {json_file.name}: {e}")
    
    print(f"Total records loaded: {len(all_records)}")
    return all_records


def create_chunks(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Convert raw NSG records into chunks suitable for RAG.
    Each chunk has: id, text, metadata
    """
    chunks = []
    seen_ids = set()
    
    for record in records:
        # Generate unique ID
        rule_id = generate_rule_id(record)
        
        # Skip duplicates
        if rule_id in seen_ids:
            continue
        seen_ids.add(rule_id)
        
        # Create chunk text for embedding
        text = create_chunk_text(record)
        
        # Build metadata
        metadata = {
            "subscription_id": str(record.get('subscription_id', '')),
            "subscription_name": str(record.get('subscription_name', '')),
            "resource_group": str(record.get('resource_group', '')),
            "vnet_name": str(record.get('vnet_name', '')),
            "subnet_name": str(record.get('subnet_name', '')),
            "nsg_name": str(record.get('nsg_name', '')),
            "rule_name": str(record.get('rule_name', '')),
            "direction": str(record.get('direction', '')),
            "priority": str(record.get('priority', '')),
            "access": str(record.get('access', '')),
            "protocol": str(record.get('protocol', '')),
            "source": str(record.get('source', '')),
            "source_port_range": str(record.get('source_port_range', '')),
            "destination": str(record.get('destination', '')),
            "destination_port_range": str(record.get('destination_port_range', '')),
            "source_asg": str(record.get('source_asg', '')),
            "destination_asg": str(record.get('destination_asg', '')),
            "description": str(record.get('description', ''))
        }
        
        chunk = {
            "id": rule_id,
            "text": text,
            "metadata": metadata
        }
        chunks.append(chunk)
    
    print(f"Created {len(chunks)} unique chunks")
    return chunks


def ingest_nsg_data(data_dir: str = NSG_DATA_DIR) -> List[Dict[str, Any]]:
    """
    Main function to ingest NSG data and return chunks.
    """
    print(f"Loading NSG data from: {data_dir}")
    records = load_all_nsg_data(data_dir)
    
    if not records:
        print("No records found!")
        return []
    
    chunks = create_chunks(records)
    return chunks


# ============================================================
# ASG DATA INGESTION
# ============================================================

def clean_value(value: Any) -> str:
    """Clean values from CSV - convert nan, NaN, None to empty string."""
    if value is None:
        return ''
    str_value = str(value).strip()
    if str_value.lower() in ['nan', 'none', '']:
        return ''
    return str_value

ASG_COLUMN_MAPPING = {
    "asg_name": "asg_name",
    "asg_resource_group": "resource_group",
    "asg_location": "location",
    "subscription_name": "subscription_name",
    "subscription_id": "subscription_id",
    "network_interfaces_count": "nic_count",
    "total_private_ips": "ip_count",
    "virtual_network": "vnet_name",
    "subnet": "subnet_name",
    "private_ip_address": "private_ip",
    "public_ip_address": "public_ip",
    "network_interface": "nic_name",
    "nic_resource_group": "nic_resource_group",
    "attached_to": "attached_to",
    "attached_type": "attached_type",
    "all_private_ips": "all_ips",
    "all_servers": "all_servers",
    "all_vnets": "all_vnets",
    # New NSG relationship fields
    "all_effective_nsgs": "all_effective_nsgs",
    "nic_nsg": "nic_nsg",
    "subnet_nsg": "subnet_nsg",
    "nsg_from_rules": "nsg_from_rules",
    "nsg_rules": "nsg_rules"
}


def create_asg_chunk_text(row: Dict[str, Any]) -> str:
    """
    Create a human-readable text description for an ASG entry.
    Includes NSG relationship information.
    """
    asg_name = clean_value(row.get('asg_name', 'Unknown'))
    subscription = clean_value(row.get('subscription_name', row.get('subscription_id', 'Unknown')))
    resource_group = clean_value(row.get('resource_group', ''))
    location = clean_value(row.get('location', ''))
    vnet = clean_value(row.get('vnet_name', ''))
    subnet = clean_value(row.get('subnet_name', ''))
    private_ip = clean_value(row.get('private_ip', ''))
    nic_name = clean_value(row.get('nic_name', ''))
    attached_to = clean_value(row.get('attached_to', ''))
    attached_type = clean_value(row.get('attached_type', ''))
    all_servers = clean_value(row.get('all_servers', ''))
    all_ips = clean_value(row.get('all_ips', ''))
    nic_count = row.get('nic_count', 0)
    ip_count = row.get('ip_count', 0)
    # NSG relationship fields
    all_effective_nsgs = clean_value(row.get('all_effective_nsgs', ''))
    nic_nsg = clean_value(row.get('nic_nsg', ''))
    subnet_nsg = clean_value(row.get('subnet_nsg', ''))
    nsg_from_rules = clean_value(row.get('nsg_from_rules', ''))
    
    text_parts = [
        f"Application Security Group: {asg_name}",
        f"ASG: {asg_name}",
        f"Subscription: {subscription}",
    ]
    
    if resource_group:
        text_parts.append(f"Resource Group: {resource_group}")
    if location:
        text_parts.append(f"Location: {location}")
    # Add NSG relationship info for better searchability
    if all_effective_nsgs:
        text_parts.append(f"Associated NSGs: {all_effective_nsgs}")
    if subnet_nsg:
        text_parts.append(f"Subnet NSG: {subnet_nsg}")
    if nic_nsg:
        text_parts.append(f"NIC NSG: {nic_nsg}")
    if nsg_from_rules:
        text_parts.append(f"NSG from Rules: {nsg_from_rules}")
    if vnet:
        text_parts.append(f"VNet: {vnet}")
    if subnet:
        text_parts.append(f"Subnet: {subnet}")
    if private_ip:
        text_parts.append(f"Private IP: {private_ip}")
    if nic_name:
        text_parts.append(f"Network Interface: {nic_name}")
    if attached_to and attached_to != 'Unattached':
        text_parts.append(f"Attached To: {attached_to}")
        text_parts.append(f"Server: {attached_to}")
        text_parts.append(f"VM: {attached_to}")
    if attached_type and attached_type != 'None':
        text_parts.append(f"Type: {attached_type}")
    if all_servers:
        text_parts.append(f"All Servers: {all_servers}")
        text_parts.append(f"Members: {all_servers}")
    if all_ips:
        text_parts.append(f"All IPs: {all_ips}")
    if nic_count:
        text_parts.append(f"NIC Count: {nic_count}")
    if ip_count:
        text_parts.append(f"IP Count: {ip_count}")
    
    return " | ".join(text_parts)


def generate_asg_id(row: Dict[str, Any]) -> str:
    """Generate a unique ID for an ASG entry."""
    key_string = f"ASG-{row.get('subscription_id', '')}-{row.get('asg_name', '')}-{row.get('private_ip', '')}-{row.get('nic_name', '')}"
    return hashlib.md5(key_string.encode()).hexdigest()[:16]


def load_asg_csv(filepath: Path) -> List[Dict[str, Any]]:
    """Load ASG CSV file and normalize."""
    try:
        df = pd.read_csv(filepath, encoding='utf-8', keep_default_na=False)
    except UnicodeDecodeError:
        df = pd.read_csv(filepath, encoding='latin-1', keep_default_na=False)
    
    if df.empty:
        return []
    
    # Rename columns
    rename_dict = {k: v for k, v in ASG_COLUMN_MAPPING.items() if k in df.columns}
    if rename_dict:
        df = df.rename(columns=rename_dict)
    
    return df.to_dict('records')


def load_all_asg_data(data_dir: str = ASG_DATA_DIR) -> List[Dict[str, Any]]:
    """Load all ASG data from the reports directory."""
    data_path = Path(data_dir)
    all_records = []
    
    if not data_path.exists():
        print(f"Warning: ASG data directory {data_dir} does not exist")
        return []
    
    # Look for detailed CSV files in root
    for csv_file in data_path.glob("asg_detailed_*.csv"):
        print(f"Loading ASG data from: {csv_file.name}")
        try:
            records = load_asg_csv(csv_file)
            all_records.extend(records)
        except Exception as e:
            print(f"  Error loading {csv_file.name}: {e}")
    
    # Also check subscription folders
    for sub_folder in data_path.iterdir():
        if sub_folder.is_dir():
            for csv_file in sub_folder.glob("asg_data.csv"):
                try:
                    records = load_asg_csv(csv_file)
                    # Add subscription name if missing
                    for r in records:
                        if 'subscription_name' not in r or not r['subscription_name']:
                            r['subscription_name'] = sub_folder.name
                    all_records.extend(records)
                except Exception as e:
                    print(f"  Error loading {csv_file.name}: {e}")
    
    print(f"Total ASG records loaded: {len(all_records)}")
    return all_records


def create_asg_chunks(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Convert ASG records into chunks for RAG."""
    chunks = []
    seen_ids = set()
    
    for record in records:
        asg_id = generate_asg_id(record)
        
        if asg_id in seen_ids:
            continue
        seen_ids.add(asg_id)
        
        text = create_asg_chunk_text(record)
        
        metadata = {
            "type": "asg",
            "asg_name": clean_value(record.get('asg_name', '')),
            "subscription_id": clean_value(record.get('subscription_id', '')),
            "subscription_name": clean_value(record.get('subscription_name', '')),
            "resource_group": clean_value(record.get('resource_group', '')),
            "location": clean_value(record.get('location', '')),
            "vnet_name": clean_value(record.get('vnet_name', '')),
            "subnet_name": clean_value(record.get('subnet_name', '')),
            "private_ip": clean_value(record.get('private_ip', '')),
            "nic_name": clean_value(record.get('nic_name', '')),
            "attached_to": clean_value(record.get('attached_to', '')),
            "attached_type": clean_value(record.get('attached_type', '')),
            "all_servers": clean_value(record.get('all_servers', '')),
            "all_ips": clean_value(record.get('all_ips', '')),
            "nic_count": clean_value(record.get('nic_count', '')),
            "ip_count": clean_value(record.get('ip_count', '')),
            # NSG relationship fields
            "all_effective_nsgs": clean_value(record.get('all_effective_nsgs', '')),
            "nic_nsg": clean_value(record.get('nic_nsg', '')),
            "subnet_nsg": clean_value(record.get('subnet_nsg', '')),
            "nsg_from_rules": clean_value(record.get('nsg_from_rules', '')),
            "nsg_rules": clean_value(record.get('nsg_rules', '')),
            "nic_resource_group": clean_value(record.get('nic_resource_group', ''))
        }
        
        chunk = {
            "id": asg_id,
            "text": text,
            "metadata": metadata
        }
        chunks.append(chunk)
    
    print(f"Created {len(chunks)} ASG chunks")
    return chunks


def ingest_asg_data(data_dir: str = ASG_DATA_DIR) -> List[Dict[str, Any]]:
    """Main function to ingest ASG data and return chunks."""
    print(f"\nLoading ASG data from: {data_dir}")
    records = load_all_asg_data(data_dir)
    
    if not records:
        print("No ASG records found!")
        return []
    
    chunks = create_asg_chunks(records)
    return chunks


def ingest_all_data(nsg_dir: str = NSG_DATA_DIR, asg_dir: str = ASG_DATA_DIR) -> List[Dict[str, Any]]:
    """Ingest both NSG and ASG data."""
    all_chunks = []
    
    # Ingest NSG rules
    nsg_chunks = ingest_nsg_data(nsg_dir)
    for chunk in nsg_chunks:
        chunk['metadata']['type'] = 'nsg_rule'
    all_chunks.extend(nsg_chunks)
    
    # Ingest ASG data
    asg_chunks = ingest_asg_data(asg_dir)
    all_chunks.extend(asg_chunks)
    
    print(f"\nTotal chunks (NSG + ASG): {len(all_chunks)}")
    return all_chunks


if __name__ == "__main__":
    # Test ingestion
    chunks = ingest_nsg_data()
    
    if chunks:
        print("\nSample chunk:")
        print(json.dumps(chunks[0], indent=2))
        
        print(f"\nTotal chunks created: {len(chunks)}")
        
        # Show some statistics
        subscriptions = set(c['metadata']['subscription_name'] for c in chunks)
        nsgs = set(c['metadata']['nsg_name'] for c in chunks)
        print(f"Unique subscriptions: {len(subscriptions)}")
        print(f"Unique NSGs: {len(nsgs)}")
