import pandas as pd
from Bio import Phylo

def get_leaf_descendants(clade):
    """Get all leaf names that are descendants of a clade"""
    if clade.is_terminal():
        return {clade.name}
    leaves = set()
    for child in clade.clades:
        leaves.update(get_leaf_descendants(child))
    return leaves

def calculate_clade_effector_prevalence(clade, presence_matrix):
    """Calculate prevalence of each effector in a clade"""
    leaf_names = get_leaf_descendants(clade)
    
    # Filter to leaves that exist in the presence matrix
    valid_leaves = [leaf for leaf in leaf_names if leaf in presence_matrix.index]
    
    if not valid_leaves:
        return pd.Series(0, index=presence_matrix.columns)
    
    # Calculate mean presence for each effector in this clade
    clade_data = presence_matrix.loc[valid_leaves]
    prevalence = clade_data.mean(axis=0)
    
    return prevalence

def sort_effectors_by_tree(tree, presence_matrix, verbose=True):
    """
    Sort effectors based on phylogenetic distribution.
    
    Parameters:
    -----------
    tree : Bio.Phylo tree object (should be rooted)
    presence_matrix : pd.DataFrame with genomes as rows, effectors as columns
    verbose : bool, print progress information
    
    Returns:
    --------
    list of effector names in sorted order
    """
    sorted_effectors = []
    processed_effectors = set()
    
    if verbose:
        print("Sorting effectors by phylogenetic splits (left-first DFS)...")
    
    def process_node(clade, depth=0):
        """Process a node and its children recursively (DFS, left-first)"""
        # Skip terminal nodes
        if clade.is_terminal():
            return
        
        children = clade.clades
        if len(children) < 2:
            # Single child, recurse into it
            for child in children:
                process_node(child, depth + 1)
            return
        
        # Get left and right children
        left_child = children[0]
        right_child = children[1]
        
        # Calculate prevalence in each child
        left_prevalence = calculate_clade_effector_prevalence(left_child, presence_matrix)
        right_prevalence = calculate_clade_effector_prevalence(right_child, presence_matrix)
        
        # Find effectors present in both children (intersection)
        intersection_effectors = []
        for effector in presence_matrix.columns:
            if effector in processed_effectors:
                continue
            
            left_prev = left_prevalence[effector]
            right_prev = right_prevalence[effector]
            
            # Include in intersection if present in both (prevalence > 0)
            if left_prev > 0 and right_prev > 0:
                avg_prev = (left_prev + right_prev) / 2
                intersection_effectors.append((effector, avg_prev, left_prev, right_prev))
        
        # Sort by average prevalence (descending)
        intersection_effectors.sort(key=lambda x: x[1], reverse=True)
        
        # Add to sorted list
        for effector, avg_prev, left_prev, right_prev in intersection_effectors:
            sorted_effectors.append(effector)
            processed_effectors.add(effector)
            
            if verbose and len(sorted_effectors) <= 10:
                print(f"  Effector {len(sorted_effectors)}: {effector} "
                      f"(depth={depth}, avg_prev={avg_prev:.2f}, "
                      f"left={left_prev:.2f}, right={right_prev:.2f})")
        
        # Recurse left-first
        process_node(left_child, depth + 1)
        process_node(right_child, depth + 1)
    
    # Start from root
    process_node(tree.root)
    
    # Add any remaining effectors not yet processed (sorted by overall prevalence)
    remaining_effectors = []
    for effector in presence_matrix.columns:
        if effector not in processed_effectors:
            overall_prev = presence_matrix[effector].mean()
            remaining_effectors.append((effector, overall_prev))
    
    remaining_effectors.sort(key=lambda x: x[1], reverse=True)
    for effector, _ in remaining_effectors:
        sorted_effectors.append(effector)
    
    if verbose:
        print(f"\nSorted {len(sorted_effectors)} effectors "
              f"({len(processed_effectors)} from tree splits, "
              f"{len(remaining_effectors)} remaining)")
    
    return sorted_effectors