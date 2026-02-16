"""
graph_model.py - Build and query an in-memory graph representation of NSG data.

Graph structure (Hierarchical Flow):
- Subscription → Resource Group → VNet → Subnet → NSG → ASG (one or many) → Server/VM → IP Address
- NSG → NSG Rules (metadata on NSG for rule details)

Relationships:
- Subscription HAS_RG Resource Group
- Resource Group HAS_VNET VNet
- VNet HAS_SUBNET Subnet
- Subnet HAS_NSG NSG
- NSG PROTECTS_ASG ASG (one NSG can protect multiple ASGs)
- ASG HAS_MEMBER Server/VM
- Server HAS_IP IP Address

Uses networkx for graph operations.
"""

import json
from pathlib import Path
from typing import List, Dict, Any, Optional, Set, Tuple
import networkx as nx

# Project paths
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
CHUNKS_PATH = DATA_DIR / "nsg_chunks.json"
GRAPH_PATH = DATA_DIR / "nsg_graph.json"


class NSGGraph:
    """
    In-memory graph representation of NSG and ASG data.
    
    Relationship Flow (Hierarchical):
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    Subscription
        ↓ HAS_RG
    Resource Group
        ↓ HAS_VNET
    VNet (Virtual Network)
        ↓ HAS_SUBNET
    Subnet
        ↓ HAS_NSG
    NSG (Network Security Group)
        ↓ PROTECTS_ASG (one or many ASGs per NSG)
    ASG (Application Security Group)
        ↓ HAS_MEMBER
    Server/VM (Virtual Machine)
        ↓ HAS_IP
    IP Address (Private IP)
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    
    This creates a traversable knowledge graph where you can query:
    - All ASGs protected by a specific NSG
    - All servers/VMs in an ASG
    - All IP addresses for servers
    - The complete hierarchy from Subscription to IP
    """
    
    def __init__(self):
        self.graph = nx.DiGraph()
        self._subscription_nodes: Set[str] = set()
        self._rg_nodes: Set[str] = set()
        self._vnet_nodes: Set[str] = set()
        self._subnet_nodes: Set[str] = set()
        self._nsg_nodes: Set[str] = set()
        self._rule_nodes: Set[str] = set()
        self._asg_nodes: Set[str] = set()
        self._vm_nodes: Set[str] = set()
        self._ip_nodes: Set[str] = set()
        # Track NSG rule counts per NSG
        self._nsg_rule_counts: Dict[str, int] = {}
    
    def _get_subscription_node_id(self, subscription_name: str) -> str:
        """Generate node ID for a subscription."""
        return f"sub:{subscription_name}"
    
    def _get_rg_node_id(self, subscription_name: str, rg_name: str) -> str:
        """Generate node ID for a resource group."""
        return f"rg:{subscription_name}:{rg_name}"
    
    def _get_vnet_node_id(self, subscription_name: str, vnet_name: str) -> str:
        """Generate node ID for a VNet."""
        return f"vnet:{subscription_name}:{vnet_name}"
    
    def _get_subnet_node_id(self, subscription_name: str, vnet_name: str, subnet_name: str) -> str:
        """Generate node ID for a Subnet."""
        return f"subnet:{subscription_name}:{vnet_name}:{subnet_name}"
    
    def _get_nsg_node_id(self, subscription_name: str, nsg_name: str) -> str:
        """Generate node ID for an NSG."""
        return f"nsg:{subscription_name}:{nsg_name}"
    
    def _get_rule_node_id(self, rule_id: str) -> str:
        """Generate node ID for a rule."""
        return f"rule:{rule_id}"
    
    def _get_asg_node_id(self, subscription_name: str, asg_name: str) -> str:
        """Generate node ID for an ASG."""
        return f"asg:{subscription_name}:{asg_name}"
    
    def _get_vm_node_id(self, subscription_name: str, vm_name: str) -> str:
        """Generate node ID for a VM."""
        return f"vm:{subscription_name}:{vm_name}"
    
    def _get_ip_node_id(self, subscription_name: str, ip_address: str) -> str:
        """Generate node ID for an IP address."""
        return f"ip:{subscription_name}:{ip_address}"
    
    def add_asg_chunk(self, chunk: Dict[str, Any]):
        """
        Add an ASG chunk to the graph with full hierarchy:
        Subscription -> Resource Group -> VNet -> Subnet -> NSG
        ASG -> VM/Server -> IP Address
        """
        metadata = chunk['metadata']
        chunk_id = chunk['id']
        
        subscription_name = metadata.get('subscription_name', 'Unknown')
        asg_name = metadata.get('asg_name', 'Unknown')
        resource_group = metadata.get('resource_group', '')
        vnet_name = metadata.get('vnet_name', '')
        subnet_name = metadata.get('subnet_name', '')
        attached_to = metadata.get('attached_to', '')
        attached_type = metadata.get('attached_type', '')
        private_ip = metadata.get('private_ip', '')
        # NSG relationship fields
        all_effective_nsgs = metadata.get('all_effective_nsgs', '')
        subnet_nsg = metadata.get('subnet_nsg', '')
        nic_nsg = metadata.get('nic_nsg', '')
        
        # Create node IDs
        sub_node = self._get_subscription_node_id(subscription_name)
        
        # Add Subscription node if not exists
        if sub_node not in self._subscription_nodes:
            self.graph.add_node(
                sub_node,
                node_type="Subscription",
                label=subscription_name,
                subscription_name=subscription_name
            )
            self._subscription_nodes.add(sub_node)
        
        # Add Resource Group node if exists
        rg_node = None
        if resource_group:
            rg_node = self._get_rg_node_id(subscription_name, resource_group)
            if rg_node not in self._rg_nodes:
                self.graph.add_node(
                    rg_node,
                    node_type="ResourceGroup",
                    label=resource_group,
                    rg_name=resource_group,
                    subscription_name=subscription_name
                )
                self._rg_nodes.add(rg_node)
                # Subscription -> Resource Group
                self.graph.add_edge(sub_node, rg_node, relationship="HAS_RG")
        
        # Add VNet node if exists
        vnet_node = None
        if vnet_name:
            vnet_node = self._get_vnet_node_id(subscription_name, vnet_name)
            if vnet_node not in self._vnet_nodes:
                self.graph.add_node(
                    vnet_node,
                    node_type="VNet",
                    label=vnet_name,
                    vnet_name=vnet_name,
                    subscription_name=subscription_name
                )
                self._vnet_nodes.add(vnet_node)
                # RG -> VNet or Sub -> VNet
                parent = rg_node if rg_node else sub_node
                if not self.graph.has_edge(parent, vnet_node):
                    self.graph.add_edge(parent, vnet_node, relationship="HAS_VNET")
        
        # Add Subnet node if exists
        subnet_node = None
        if subnet_name and vnet_name:
            subnet_node = self._get_subnet_node_id(subscription_name, vnet_name, subnet_name)
            if subnet_node not in self._subnet_nodes:
                self.graph.add_node(
                    subnet_node,
                    node_type="Subnet",
                    label=subnet_name,
                    subnet_name=subnet_name,
                    vnet_name=vnet_name,
                    subscription_name=subscription_name,
                    nsg_name=subnet_nsg
                )
                self._subnet_nodes.add(subnet_node)
                # VNet -> Subnet
                if vnet_node:
                    if not self.graph.has_edge(vnet_node, subnet_node):
                        self.graph.add_edge(vnet_node, subnet_node, relationship="HAS_SUBNET")
        
        # Add NSG nodes from all_effective_nsgs (can be multiple)
        if all_effective_nsgs:
            nsg_list = [n.strip() for n in all_effective_nsgs.split(',') if n.strip()]
            for nsg_name_item in nsg_list:
                nsg_node = self._get_nsg_node_id(subscription_name, nsg_name_item)
                if nsg_node not in self._nsg_nodes:
                    self.graph.add_node(
                        nsg_node,
                        node_type="NSG",
                        label=nsg_name_item,
                        nsg_name=nsg_name_item,
                        subscription_name=subscription_name,
                        vnet_name=vnet_name,
                        subnet_name=subnet_name,
                        resource_group=resource_group,
                        rule_count=0,
                        rules=[]  # Store rules as list
                    )
                    self._nsg_nodes.add(nsg_node)
                    # Subnet -> NSG
                    if subnet_node and not self.graph.has_edge(subnet_node, nsg_node):
                        self.graph.add_edge(subnet_node, nsg_node, relationship="HAS_NSG")
                    elif not subnet_node:
                        # Direct Sub -> NSG if no subnet
                        if not self.graph.has_edge(sub_node, nsg_node):
                            self.graph.add_edge(sub_node, nsg_node, relationship="HAS_NSG")
        
        # Add ASG node
        asg_node = self._get_asg_node_id(subscription_name, asg_name)
        if asg_node not in self._asg_nodes:
            # Create a descriptive label with resource group
            asg_label = f"{asg_name}\n(RG: {resource_group})" if resource_group else asg_name
            self.graph.add_node(
                asg_node,
                node_type="ASG",
                label=asg_label,
                asg_name=asg_name,
                subscription_name=subscription_name,
                resource_group=resource_group,
                location=metadata.get('location', ''),
                vnet_name=vnet_name,
                subnet_name=subnet_name,
                nic_count=metadata.get('nic_count', ''),
                ip_count=metadata.get('ip_count', ''),
                all_servers=metadata.get('all_servers', ''),
                all_ips=metadata.get('all_ips', ''),
                all_effective_nsgs=all_effective_nsgs,
                subnet_nsg=subnet_nsg,
                nic_nsg=nic_nsg,
                nsg_rule_count=metadata.get('nsg_rule_count', 0),
                text=chunk['text']
            )
            self._asg_nodes.add(asg_node)
            
            # Link NSG(s) -> ASG (one or many ASGs per NSG)
            # The flow is: Subscription → RG → VNet → Subnet → NSG → ASG
            if all_effective_nsgs:
                for nsg_name_item in [n.strip() for n in all_effective_nsgs.split(',') if n.strip()]:
                    nsg_node = self._get_nsg_node_id(subscription_name, nsg_name_item)
                    if nsg_node in self._nsg_nodes:
                        if not self.graph.has_edge(nsg_node, asg_node):
                            self.graph.add_edge(nsg_node, asg_node, relationship="PROTECTS_ASG")
        
        # Process ALL servers from all_servers field (comma-separated)
        all_servers = metadata.get('all_servers', '')
        all_ips = metadata.get('all_ips', '')
        
        # Parse server names and IP addresses
        server_list = [s.strip() for s in all_servers.split(',') if s.strip()] if all_servers else []
        ip_list = [ip.strip() for ip in all_ips.split(',') if ip.strip()] if all_ips else []
        
        # If we have servers, create nodes for all of them
        if server_list:
            for idx, server_name in enumerate(server_list):
                vm_node = self._get_vm_node_id(subscription_name, server_name)
                
                # Get corresponding IP if available
                server_ip = ip_list[idx] if idx < len(ip_list) else ''
                
                if vm_node not in self._vm_nodes:
                    # Create descriptive label with server name and IP
                    vm_label = f"{server_name}\nIP: {server_ip}" if server_ip else server_name
                    self.graph.add_node(
                        vm_node,
                        node_type="VM",
                        label=vm_label,
                        vm_name=server_name,
                        subscription_name=subscription_name,
                        private_ip=server_ip,
                        asg_name=asg_name,
                        vnet_name=vnet_name,
                        subnet_name=subnet_name,
                        resource_group=resource_group
                    )
                    self._vm_nodes.add(vm_node)
                
                # ASG -> VM (ASG has member VM)
                if not self.graph.has_edge(asg_node, vm_node):
                    self.graph.add_edge(asg_node, vm_node, relationship="HAS_MEMBER")
                
                # Add IP Address node if exists
                if server_ip:
                    ip_node = self._get_ip_node_id(subscription_name, server_ip)
                    if ip_node not in self._ip_nodes:
                        # Create descriptive label for IP
                        ip_label = f"{server_ip}\n({server_name})"
                        self.graph.add_node(
                            ip_node,
                            node_type="IP",
                            label=ip_label,
                            ip_address=server_ip,
                            subscription_name=subscription_name,
                            vm_name=server_name,
                            asg_name=asg_name,
                            vnet_name=vnet_name,
                            subnet_name=subnet_name,
                            resource_group=resource_group
                        )
                        self._ip_nodes.add(ip_node)
                    
                    # VM -> IP
                if not self.graph.has_edge(vm_node, ip_node):
                    self.graph.add_edge(vm_node, ip_node, relationship="HAS_IP")
    
    def add_nsg_rule_metadata(self, chunk: Dict[str, Any]):
        """Add NSG rule information as metadata to NSG nodes."""
        metadata = chunk.get('metadata', {})
        rule_id = chunk['id']
        
        subscription_name = metadata.get('subscription_name', 'Unknown')
        nsg_name = metadata.get('nsg_name', 'Unknown')
        resource_group = metadata.get('resource_group', '')
        vnet_name = metadata.get('vnet_name', '')
        subnet_name = metadata.get('subnet_name', '')
        
        # Create node IDs
        sub_node = self._get_subscription_node_id(subscription_name)
        nsg_node = self._get_nsg_node_id(subscription_name, nsg_name)
        
        # Add Subscription node if not exists
        if sub_node not in self._subscription_nodes:
            self.graph.add_node(
                sub_node,
                node_type="Subscription",
                label=subscription_name,
                subscription_name=subscription_name
            )
            self._subscription_nodes.add(sub_node)
        
        # Add Resource Group node if exists
        rg_node = None
        if resource_group:
            rg_node = self._get_rg_node_id(subscription_name, resource_group)
            if rg_node not in self._rg_nodes:
                self.graph.add_node(
                    rg_node,
                    node_type="ResourceGroup",
                    label=resource_group,
                    rg_name=resource_group,
                    subscription_name=subscription_name
                )
                self._rg_nodes.add(rg_node)
                self.graph.add_edge(sub_node, rg_node, relationship="HAS_RG")
        
        # Add VNet node if exists
        vnet_node = None
        if vnet_name:
            vnet_node = self._get_vnet_node_id(subscription_name, vnet_name)
            if vnet_node not in self._vnet_nodes:
                self.graph.add_node(
                    vnet_node,
                    node_type="VNet",
                    label=vnet_name,
                    vnet_name=vnet_name,
                    subscription_name=subscription_name
                )
                self._vnet_nodes.add(vnet_node)
                parent = rg_node if rg_node else sub_node
                if not self.graph.has_edge(parent, vnet_node):
                    self.graph.add_edge(parent, vnet_node, relationship="HAS_VNET")
        
        # Add Subnet node if exists
        subnet_node = None
        if subnet_name and vnet_name:
            subnet_node = self._get_subnet_node_id(subscription_name, vnet_name, subnet_name)
            if subnet_node not in self._subnet_nodes:
                self.graph.add_node(
                    subnet_node,
                    node_type="Subnet",
                    label=subnet_name,
                    subnet_name=subnet_name,
                    vnet_name=vnet_name,
                    subscription_name=subscription_name
                )
                self._subnet_nodes.add(subnet_node)
                if vnet_node and not self.graph.has_edge(vnet_node, subnet_node):
                    self.graph.add_edge(vnet_node, subnet_node, relationship="HAS_SUBNET")
        
        # Add NSG node if not exists
        if nsg_node not in self._nsg_nodes:
            self.graph.add_node(
                nsg_node,
                node_type="NSG",
                label=nsg_name,
                nsg_name=nsg_name,
                subscription_name=subscription_name,
                resource_group=resource_group,
                vnet_name=vnet_name,
                subnet_name=subnet_name,
                rule_count=0,
                rules=[]
            )
            self._nsg_nodes.add(nsg_node)
            
            # Link NSG to subnet or subscription
            if subnet_node and not self.graph.has_edge(subnet_node, nsg_node):
                self.graph.add_edge(subnet_node, nsg_node, relationship="HAS_NSG")
            elif not subnet_node:
                self.graph.add_edge(sub_node, nsg_node, relationship="HAS_NSG")
        
        # Track NSG rule count and store rule metadata on NSG node
        if nsg_node not in self._nsg_rule_counts:
            self._nsg_rule_counts[nsg_node] = 0
        
        self._nsg_rule_counts[nsg_node] += 1
        
        # Store rule as metadata on NSG node
        rule_data = {
            'rule_id': rule_id,
            'rule_name': metadata.get('rule_name', ''),
            'rule_number': self._nsg_rule_counts[nsg_node],
            'direction': metadata.get('direction', ''),
            'priority': metadata.get('priority', ''),
            'access': metadata.get('access', ''),
            'protocol': metadata.get('protocol', ''),
            'source': metadata.get('source', ''),
            'source_port_range': metadata.get('source_port_range', ''),
            'destination': metadata.get('destination', ''),
            'destination_port_range': metadata.get('destination_port_range', ''),
            'source_asg': metadata.get('source_asg', ''),
            'destination_asg': metadata.get('destination_asg', ''),
            'description': metadata.get('description', ''),
            'text': chunk['text']
        }
        
        if nsg_node in self._nsg_nodes:
            if 'rules' not in self.graph.nodes[nsg_node]:
                self.graph.nodes[nsg_node]['rules'] = []
            self.graph.nodes[nsg_node]['rules'].append(rule_data)
            self.graph.nodes[nsg_node]['rule_count'] = self._nsg_rule_counts[nsg_node]
    
    def add_chunk(self, chunk: Dict[str, Any]):
        """Add a chunk (NSG rule or ASG entry) to the graph, creating necessary nodes and edges."""
        metadata = chunk.get('metadata', {})
        
        # Check if this is an ASG chunk
        if metadata.get('type') == 'asg':
            self.add_asg_chunk(chunk)
            return
        
        # NSG rule - add as metadata to NSG node
        self.add_nsg_rule_metadata(chunk)
        
        subscription_name = metadata.get('subscription_name', 'Unknown')
        nsg_name = metadata.get('nsg_name', 'Unknown')
        resource_group = metadata.get('resource_group', '')
        vnet_name = metadata.get('vnet_name', '')
        subnet_name = metadata.get('subnet_name', '')
        
        # Create node IDs
        sub_node = self._get_subscription_node_id(subscription_name)
        nsg_node = self._get_nsg_node_id(subscription_name, nsg_name)
        rule_node = self._get_rule_node_id(rule_id)
        
        # Add Subscription node if not exists
        if sub_node not in self._subscription_nodes:
            self.graph.add_node(
                sub_node,
                node_type="Subscription",
                label=subscription_name,
                subscription_name=subscription_name
            )
            self._subscription_nodes.add(sub_node)
        
        # Add Resource Group node if exists
        rg_node = None
        if resource_group:
            rg_node = self._get_rg_node_id(subscription_name, resource_group)
            if rg_node not in self._rg_nodes:
                self.graph.add_node(
                    rg_node,
                    node_type="ResourceGroup",
                    label=resource_group,
                    rg_name=resource_group,
                    subscription_name=subscription_name
                )
                self._rg_nodes.add(rg_node)
                self.graph.add_edge(sub_node, rg_node, relationship="HAS_RG")
        
        # Add VNet node if exists
        vnet_node = None
        if vnet_name:
            vnet_node = self._get_vnet_node_id(subscription_name, vnet_name)
            if vnet_node not in self._vnet_nodes:
                self.graph.add_node(
                    vnet_node,
                    node_type="VNet",
                    label=vnet_name,
                    vnet_name=vnet_name,
                    subscription_name=subscription_name
                )
                self._vnet_nodes.add(vnet_node)
                parent = rg_node if rg_node else sub_node
                if not self.graph.has_edge(parent, vnet_node):
                    self.graph.add_edge(parent, vnet_node, relationship="HAS_VNET")
        
        # Add Subnet node if exists
        subnet_node = None
        if subnet_name and vnet_name:
            subnet_node = self._get_subnet_node_id(subscription_name, vnet_name, subnet_name)
            if subnet_node not in self._subnet_nodes:
                self.graph.add_node(
                    subnet_node,
                    node_type="Subnet",
                    label=subnet_name,
                    subnet_name=subnet_name,
                    vnet_name=vnet_name,
                    subscription_name=subscription_name
                )
                self._subnet_nodes.add(subnet_node)
                if vnet_node and not self.graph.has_edge(vnet_node, subnet_node):
                    self.graph.add_edge(vnet_node, subnet_node, relationship="HAS_SUBNET")
        
        # Add NSG node if not exists
        if nsg_node not in self._nsg_nodes:
            self.graph.add_node(
                nsg_node,
                node_type="NSG",
                label=nsg_name,
                nsg_name=nsg_name,
                subscription_name=subscription_name,
                resource_group=resource_group,
                vnet_name=vnet_name,
                subnet_name=subnet_name,
                rule_count=0  # Will be updated as rules are added
            )
            self._nsg_nodes.add(nsg_node)
            
            # Link NSG to subnet or subscription
            if subnet_node and not self.graph.has_edge(subnet_node, nsg_node):
                self.graph.add_edge(subnet_node, nsg_node, relationship="HAS_NSG")
            elif not subnet_node:
                self.graph.add_edge(sub_node, nsg_node, relationship="HAS_NSG")
        
        # Track NSG rule count and store rule metadata on NSG node
        if nsg_node not in self._nsg_rule_counts:
            self._nsg_rule_counts[nsg_node] = 0
            self.graph.nodes[nsg_node]['rules'] = []
        
        self._nsg_rule_counts[nsg_node] += 1
        
        # Store rule as metadata on NSG node (not as separate node)
        rule_data = {
            'rule_id': rule_id,
            'rule_name': metadata.get('rule_name', ''),
            'rule_number': self._nsg_rule_counts[nsg_node],
            'direction': metadata.get('direction', ''),
            'priority': metadata.get('priority', ''),
            'access': metadata.get('access', ''),
            'protocol': metadata.get('protocol', ''),
            'source': metadata.get('source', ''),
            'source_port_range': metadata.get('source_port_range', ''),
            'destination': metadata.get('destination', ''),
            'destination_port_range': metadata.get('destination_port_range', ''),
            'source_asg': metadata.get('source_asg', ''),
            'destination_asg': metadata.get('destination_asg', ''),
            'description': metadata.get('description', ''),
            'text': chunk['text']
        }
        
        if nsg_node in self._nsg_nodes:
            self.graph.nodes[nsg_node]['rules'].append(rule_data)
            self.graph.nodes[nsg_node]['rule_count'] = self._nsg_rule_counts[nsg_node]
    
    def add_chunk(self, chunk: Dict[str, Any]):
        """Add a chunk (NSG rule or ASG entry) to the graph, creating necessary nodes and edges."""
        metadata = chunk.get('metadata', {})
        
        # Check if this is an ASG chunk
        if metadata.get('type') == 'asg':
            self.add_asg_chunk(chunk)
            return
        
        # NSG rule - add as metadata to NSG node
        self.add_nsg_rule_metadata(chunk)
    
    def build_from_chunks(self, chunks: List[Dict[str, Any]]):
        """Build the graph from a list of chunks."""
        print(f"Building graph from {len(chunks)} chunks...")
        
        # First pass: add ASG chunks to create ASG nodes first
        # This allows NSG rules to link to them in the second pass
        asg_chunks = [c for c in chunks if c.get('metadata', {}).get('type') == 'asg']
        nsg_chunks = [c for c in chunks if c.get('metadata', {}).get('type') != 'asg']
        
        print(f"  Processing {len(asg_chunks)} ASG entries...")
        for chunk in asg_chunks:
            self.add_chunk(chunk)
        
        print(f"  Processing {len(nsg_chunks)} NSG rules (as metadata)...")
        for chunk in nsg_chunks:
            self.add_chunk(chunk)
        
        print(f"Graph built: {self.graph.number_of_nodes()} nodes, {self.graph.number_of_edges()} edges")
        print(f"  Subscriptions: {len(self._subscription_nodes)}")
        print(f"  Resource Groups: {len(self._rg_nodes)}")
        print(f"  VNets: {len(self._vnet_nodes)}")
        print(f"  Subnets: {len(self._subnet_nodes)}")
        print(f"  NSGs: {len(self._nsg_nodes)} (with {sum(self._nsg_rule_counts.values())} total rules as metadata)")
        print(f"  ASGs: {len(self._asg_nodes)}")
        print(f"  VMs: {len(self._vm_nodes)}")
        print(f"  IPs: {len(self._ip_nodes)}")
        print(f"\nHierarchy Flow: Subscription → RG → VNet → Subnet → NSG → ASG (one or many) → VM → IP")
    
    def get_rules_for_nsg(self, nsg_name: str, subscription_name: Optional[str] = None) -> List[Dict[str, Any]]:
        """Get all rules for a given NSG (from metadata)."""
        for node_id in self._nsg_nodes:
            node_data = self.graph.nodes[node_id]
            if node_data['nsg_name'] == nsg_name:
                if subscription_name and node_data['subscription_name'] != subscription_name:
                    continue
                
                # Return rules from node metadata
                return node_data.get('rules', [])
        
        return []
    
    def get_nsgs_for_subscription(self, subscription_name: str) -> List[Dict[str, Any]]:
        """Get all NSGs for a given subscription."""
        nsgs = []
        
        # Traverse: Subscription -> RG -> VNet -> Subnet -> NSG
        sub_node = self._get_subscription_node_id(subscription_name)
        
        if sub_node in self.graph:
            # Find all NSGs in this subscription by traversing the graph
            for node_id in self._nsg_nodes:
                node_data = self.graph.nodes[node_id]
                if node_data.get('subscription_name') == subscription_name:
                    nsgs.append(node_data)
        
        return nsgs
    
    def get_asgs_for_nsg(self, nsg_name: str, subscription_name: Optional[str] = None) -> List[Dict[str, Any]]:
        """Get all ASGs protected by a given NSG."""
        asgs = []
        
        for node_id in self._nsg_nodes:
            node_data = self.graph.nodes[node_id]
            if node_data['nsg_name'] == nsg_name:
                if subscription_name and node_data['subscription_name'] != subscription_name:
                    continue
                
                # Get all ASG successors (NSG -> ASG)
                for successor in self.graph.successors(node_id):
                    if successor in self._asg_nodes:
                        asgs.append(self.graph.nodes[successor])
        
        return asgs
    
    def get_rule_neighbours(self, rule_id: str) -> Dict[str, Any]:
        """
        Get the NSG and rule details for a given rule ID.
        Since rules are now metadata, this searches NSG node metadata.
        """
        for nsg_node_id in self._nsg_nodes:
            node_data = self.graph.nodes[nsg_node_id]
            rules = node_data.get('rules', [])
            
            for rule in rules:
                if rule['rule_id'] == rule_id:
                    return {
                        "rule": rule,
                        "parent_nsg": {
                            "nsg_name": node_data['nsg_name'],
                            "subscription_name": node_data['subscription_name'],
                            "resource_group": node_data.get('resource_group', ''),
                            "rule_count": node_data.get('rule_count', 0)
                        },
                        "sibling_rules": [r for r in rules if r['rule_id'] != rule_id]
                    }
        
        return {"error": "Rule not found"}
    
    def get_subgraph_for_rules(self, rule_ids: List[str]) -> nx.DiGraph:
        """
        Build a subgraph containing specified NSGs (rules are metadata now), their ASGs, and VMs.
        """
        subgraph = nx.DiGraph()
        
        # Find NSGs that contain these rule IDs
        for nsg_node_id in self._nsg_nodes:
            node_data = self.graph.nodes[nsg_node_id]
            rules = node_data.get('rules', [])
            
            # Check if any of the requested rule_ids are in this NSG
            matching_rules = [r for r in rules if r['rule_id'] in rule_ids]
            
            if matching_rules:
                # Add NSG node with filtered rules
                nsg_data = dict(node_data)
                nsg_data['rules'] = matching_rules  # Only include matching rules
                subgraph.add_node(nsg_node_id, **nsg_data)
                
                # Find and add parent subscription
                sub_node = self._get_subscription_node_id(node_data['subscription_name'])
                if sub_node in self.graph:
                    subgraph.add_node(sub_node, **self.graph.nodes[sub_node])
                    subgraph.add_edge(sub_node, nsg_node_id, relationship="HAS_NSG")
                
                # Add ASGs protected by this NSG (limit to 5)
                asg_count = 0
                for successor in self.graph.successors(nsg_node_id):
                    if successor in self._asg_nodes and asg_count < 5:
                        subgraph.add_node(successor, **self.graph.nodes[successor])
                        subgraph.add_edge(nsg_node_id, successor, relationship="PROTECTS_ASG")
                        
                        # Add VMs in this ASG (limit to 3 per ASG)
                        vm_count = 0
                        for vm_successor in self.graph.successors(successor):
                            if vm_successor in self._vm_nodes and vm_count < 3:
                                subgraph.add_node(vm_successor, **self.graph.nodes[vm_successor])
                                subgraph.add_edge(successor, vm_successor, relationship="HAS_MEMBER")
                                vm_count += 1
                        
                        asg_count += 1
        
        return subgraph
    
    def get_subgraph_for_asg(self, asg_name: str, subscription_name: Optional[str] = None) -> nx.DiGraph:
        """
        Build a subgraph for an ASG showing its members and NSGs that protect it.
        """
        subgraph = nx.DiGraph()
        
        for node_id in self._asg_nodes:
            node_data = self.graph.nodes[node_id]
            if node_data['asg_name'] == asg_name:
                if subscription_name and node_data['subscription_name'] != subscription_name:
                    continue
                
                # Add ASG node
                subgraph.add_node(node_id, **node_data)
                
                # Add parent subscription
                sub_node = self._get_subscription_node_id(node_data['subscription_name'])
                if sub_node in self.graph:
                    subgraph.add_node(sub_node, **self.graph.nodes[sub_node])
                
                # Add NSGs that protect this ASG (predecessors)
                for predecessor in self.graph.predecessors(node_id):
                    if predecessor in self._nsg_nodes:
                        subgraph.add_node(predecessor, **self.graph.nodes[predecessor])
                        subgraph.add_edge(predecessor, node_id, relationship="PROTECTS_ASG")
                
                # Add VM members
                for successor in self.graph.successors(node_id):
                    if successor in self._vm_nodes:
                        subgraph.add_node(successor, **self.graph.nodes[successor])
                        subgraph.add_edge(node_id, successor, relationship="HAS_MEMBER")
        
        return subgraph
    
    def get_all_subscriptions(self) -> List[str]:
        """Get list of all subscription names."""
        return sorted([
            self.graph.nodes[n]['subscription_name']
            for n in self._subscription_nodes
        ])
    
    def get_all_nsgs(self) -> List[Dict[str, str]]:
        """Get list of all NSGs with their subscriptions."""
        return sorted([
            {
                "nsg_name": self.graph.nodes[n]['nsg_name'],
                "subscription_name": self.graph.nodes[n]['subscription_name']
            }
            for n in self._nsg_nodes
        ], key=lambda x: (x['subscription_name'], x['nsg_name']))
    
    def get_stats(self) -> Dict[str, int]:
        """Get graph statistics."""
        total_rule_count = sum(self._nsg_rule_counts.values())
        avg_rules_per_nsg = total_rule_count / len(self._nsg_nodes) if self._nsg_nodes else 0
        
        return {
            "total_nodes": self.graph.number_of_nodes(),
            "total_edges": self.graph.number_of_edges(),
            "subscriptions": len(self._subscription_nodes),
            "resource_groups": len(self._rg_nodes),
            "vnets": len(self._vnet_nodes),
            "subnets": len(self._subnet_nodes),
            "nsgs": len(self._nsg_nodes),
            "total_nsg_rules": total_rule_count,
            "avg_rules_per_nsg": round(avg_rules_per_nsg, 2),
            "asgs": len(self._asg_nodes),
            "vms": len(self._vm_nodes),
            "ips": len(self._ip_nodes)
        }
    
    def get_all_asgs(self) -> List[Dict[str, str]]:
        """Get list of all ASGs with their subscriptions."""
        return sorted([
            {
                "asg_name": self.graph.nodes[n]['asg_name'],
                "subscription_name": self.graph.nodes[n]['subscription_name'],
                "nic_count": self.graph.nodes[n].get('nic_count', ''),
                "all_servers": self.graph.nodes[n].get('all_servers', '')
            }
            for n in self._asg_nodes
        ], key=lambda x: (x['subscription_name'], x['asg_name']))
    
    def get_vms_for_asg(self, asg_name: str, subscription_name: Optional[str] = None) -> List[Dict[str, Any]]:
        """Get all VMs that are members of a given ASG."""
        vms = []
        
        for node_id in self._asg_nodes:
            node_data = self.graph.nodes[node_id]
            if node_data['asg_name'] == asg_name:
                if subscription_name and node_data['subscription_name'] != subscription_name:
                    continue
                
                # Get all VM successors (members)
                for successor in self.graph.successors(node_id):
                    if successor in self._vm_nodes:
                        vms.append(self.graph.nodes[successor])
        
        return vms
    
    def get_asgs_for_subscription(self, subscription_name: str) -> List[Dict[str, Any]]:
        """Get all ASGs for a given subscription."""
        asgs = []
        
        # Find all ASGs in this subscription
        for node_id in self._asg_nodes:
            node_data = self.graph.nodes[node_id]
            if node_data.get('subscription_name') == subscription_name:
                asgs.append(node_data)
        
        return asgs
    
    def get_rules_using_asg(self, asg_name: str, subscription_name: Optional[str] = None) -> List[Dict[str, Any]]:
        """Get all NSG rules that reference a given ASG (from NSG metadata)."""
        rules = []
        
        # Find NSGs that protect this ASG
        for node_id in self._asg_nodes:
            node_data = self.graph.nodes[node_id]
            if node_data['asg_name'] == asg_name:
                if subscription_name and node_data['subscription_name'] != subscription_name:
                    continue
                
                # Get NSG predecessors and their rules
                for predecessor in self.graph.predecessors(node_id):
                    if predecessor in self._nsg_nodes:
                        nsg_data = self.graph.nodes[predecessor]
                        nsg_rules = nsg_data.get('rules', [])
                        
                        # Filter rules that reference this ASG
                        for rule in nsg_rules:
                            if (rule.get('source_asg') == asg_name or 
                                rule.get('destination_asg') == asg_name):
                                rules.append(rule)
        
        return rules
    
    def get_hierarchy_path(self, asg_name: str, subscription_name: Optional[str] = None) -> Dict[str, Any]:
        """
        Get the complete hierarchy path for an ASG:
        Subscription → Resource Group → VNet → Subnet → NSG → ASG (one or many) → Server → IP
        
        Returns a dictionary with the complete path and all intermediate nodes.
        """
        result = {
            "asg_name": asg_name,
            "subscription_name": subscription_name,
            "hierarchy": [],
            "path_found": False
        }
        
        # Find the ASG node
        asg_node_id = None
        for node_id in self._asg_nodes:
            node_data = self.graph.nodes[node_id]
            if node_data['asg_name'] == asg_name:
                if subscription_name and node_data['subscription_name'] != subscription_name:
                    continue
                asg_node_id = node_id
                break
        
        if not asg_node_id:
            return result
        
        asg_data = self.graph.nodes[asg_node_id]
        sub_name = asg_data['subscription_name']
        
        # Build path: Subscription → RG → VNet → Subnet → NSG → ASG → VM → IP
        path = []
        
        # 1. Subscription
        sub_node = self._get_subscription_node_id(sub_name)
        if sub_node in self.graph:
            path.append({
                "level": "Subscription",
                "name": sub_name,
                "type": "Subscription"
            })
        
        # 2. Resource Group
        rg_name = asg_data.get('resource_group', '')
        if rg_name:
            path.append({
                "level": "Resource Group",
                "name": rg_name,
                "type": "ResourceGroup"
            })
        
        # 3. VNet
        vnet_name = asg_data.get('vnet_name', '')
        if vnet_name:
            path.append({
                "level": "VNet",
                "name": vnet_name,
                "type": "VNet"
            })
        
        # 4. Subnet
        subnet_name = asg_data.get('subnet_name', '')
        if subnet_name:
            path.append({
                "level": "Subnet",
                "name": subnet_name,
                "type": "Subnet"
            })
        
        # 5. NSG(s) - can be multiple NSGs protecting one ASG
        all_nsgs = asg_data.get('all_effective_nsgs', '')
        if all_nsgs:
            nsg_list = [n.strip() for n in all_nsgs.split(',') if n.strip()]
            for nsg_name in nsg_list:
                nsg_node = self._get_nsg_node_id(sub_name, nsg_name)
                rule_count = 0
                if nsg_node in self.graph:
                    rule_count = self.graph.nodes[nsg_node].get('rule_count', 0)
                
                path.append({
                    "level": "NSG",
                    "name": nsg_name,
                    "type": "NSG",
                    "rule_count": rule_count
                })
        
        # 6. ASG
        path.append({
            "level": "ASG",
            "name": asg_name,
            "type": "ASG",
            "nic_count": asg_data.get('nic_count', ''),
            "ip_count": asg_data.get('ip_count', ''),
            "nsg_rule_count": asg_data.get('nsg_rule_count', 0)
        })
        
        # 7. Servers/VMs
        servers = asg_data.get('all_servers', '')
        if servers:
            server_list = [s.strip() for s in servers.split(',') if s.strip()]
            for server in server_list[:5]:  # Limit to first 5 servers
                path.append({
                    "level": "Server",
                    "name": server,
                    "type": "VM"
                })
        
        # 8. IP Addresses
        ips = asg_data.get('all_ips', '')
        if ips:
            ip_list = [ip.strip() for ip in ips.split(',') if ip.strip()]
            for ip in ip_list[:5]:  # Limit to first 5 IPs
                path.append({
                    "level": "IP Address",
                    "name": ip,
                    "type": "IP"
                })
        
        result["hierarchy"] = path
        result["path_found"] = len(path) > 0
        
        return result


# Global graph instance
_graph_instance: Optional[NSGGraph] = None


def get_graph() -> NSGGraph:
    """Get or create the global graph instance."""
    global _graph_instance
    if _graph_instance is None:
        _graph_instance = NSGGraph()
    return _graph_instance


def build_graph_from_chunks(chunks: List[Dict[str, Any]]) -> NSGGraph:
    """Build a new graph from chunks."""
    global _graph_instance
    _graph_instance = NSGGraph()
    _graph_instance.build_from_chunks(chunks)
    return _graph_instance


def load_graph_from_chunks_file() -> NSGGraph:
    """Load graph from the saved chunks file."""
    if not CHUNKS_PATH.exists():
        raise FileNotFoundError(f"Chunks file not found: {CHUNKS_PATH}")
    
    with open(CHUNKS_PATH, 'r', encoding='utf-8') as f:
        chunks = json.load(f)
    
    return build_graph_from_chunks(chunks)


if __name__ == "__main__":
    print("=" * 60)
    print("Building NSG Graph")
    print("=" * 60)
    
    graph = load_graph_from_chunks_file()
    
    print("\nGraph Statistics:")
    stats = graph.get_stats()
    for key, value in stats.items():
        print(f"  {key}: {value}")
    
    # Test queries
    print("\nSample Subscriptions:")
    subs = graph.get_all_subscriptions()[:5]
    for sub in subs:
        print(f"  - {sub}")
    
    if subs:
        print(f"\nNSGs in '{subs[0]}':")
        nsgs = graph.get_nsgs_for_subscription(subs[0])[:5]
        for nsg in nsgs:
            print(f"  - {nsg['nsg_name']}")
