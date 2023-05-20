import random
from graphviz import Digraph


class Node:
    def __init__(self, new_key, new_value, left=None, right=None, parent=None):
        """Constructor for Node."""
        self.key = new_key  # unique identifier for node
        self.value = new_value  # weight associated with node
        self.active = True  # status of node (active / inactive)
        self.weight = new_value  # overall weight of node (own value + children's weight)
        self.parent = parent  # parent node reference
        self.left = left  # left child node reference
        self.right = right  # right child node reference


class WeightedBinaryTree:
    def __init__(self):
        """Constructor for WeightedBinaryTree."""
        self.root = None  # root node reference

    def build_tree(self, weights):
        keys_and_weights = list(enumerate(weights))
        random.shuffle(keys_and_weights)  # Shuffle keys and weights
        for key, weight in keys_and_weights:
            self.insert(key, weight)

    def insert(self, new_key, new_value):
        """Public method to insert a new node."""
        if self.root is None:  # if tree is empty
            self.root = Node(new_key, new_value)
        else:  # if tree is not empty
            self._insert(self.root, new_key, new_value)

    def _insert(self, node, new_key, new_value):
        """Private method to find the correct location and insert the node."""
        if new_key < node.key:  # if new_key of new node is less, insert into left subtree
            if node.left is None:  # if left child does not exist
                node.left = Node(new_key, new_value, parent=node)
                self._update_weights(node.left)
            else:
                self._insert(node.left, new_key, new_value)
        else:  # if new_key of new node is greater or equal, insert into right subtree
            if node.right is None:  # if right child does not exist
                node.right = Node(new_key, new_value, parent=node)
                self._update_weights(node.right)
            else:
                self._insert(node.right, new_key, new_value)

    def _update_weights(self, node):
        """Private method to update the weights after a node has been inserted."""
        while node:  # traverse upwards to root
            node.weight = (node.value if node.active else 0) + \
                          (node.left.weight if node.left else 0) + \
                          (node.right.weight if node.right else 0)
            node = node.parent  # go to parent node

    def deactivate(self, *keys):
        """Public method to deactivate one or more nodes."""
        for key in keys:
            node = self._find(self.root, key)
            if not node:
                raise ValueError(f"Node with key {key} not found.")
            node.active = False
            self._update_weights(node)

    def activate(self, *keys):
        """Public method to activate one or more nodes."""
        for key in keys:
            node = self._find(self.root, key)
            if not node:
                raise ValueError(f"Node with key {key} not found.")
            node.active = True
            self._update_weights(node)

    def _find(self, node, key_):
        """Private method to find a node by its new_key."""
        if node is None:  # base case - node not found
            return None
        if key_ < node.key:  # new_key is less than node's new_key
            return self._find(node.left, key_)
        elif key_ > node.key:  # new_key is greater than node's new_key
            return self._find(node.right, key_)
        else:  # new_key is equal to node's new_key
            return node

    def _get_random_key(self, node, rand):
        """Private method to find a random node based on its weight."""
        if node is None:  # base case - node not found
            return None

        left_weight = node.left.weight if node.left else 0
        if rand < left_weight:  # rand lies within the weight of left subtree
            return self._get_random_key(node.left, rand)
        else:
            rand -= left_weight  # reduce rand by the weight of left subtree
            if node.active and rand < node.value:  # rand lies within node's weight
                return node.key
            else:  # rand lies within the weight of right subtree
                return self._get_random_key(node.right, rand - (node.value if node.active else 0))

    def get_random_key(self):
        """Public method to return a random node new_key."""
        if self.root is None or self.root.weight == 0:  # if tree is empty or no active node exists
            return None
        else:
            rand_weight = random.uniform(0, self.root.weight)
            return self._get_random_key(self.root, rand_weight)

    def full_deactivated(self):
        """Check if all nodes in the tree are deactivated."""
        return all(not node.active for node in self._traverse_in_order())

    def _traverse_in_order(self, node=None):
        """Traverse the tree in-order and yield nodes."""
        if node is None:
            node = self.root

        if node.left:
            yield from self._traverse_in_order(node.left)

        yield node

        if node.right:
            yield from self._traverse_in_order(node.right)

    def generate_dot(self, node=None, dot=None, parent=None):
        """Generate the DOT representation of the tree."""
        if node is None:
            node = self.root

        if dot is None:
            dot = Digraph()
            dot.attr('node', shape='circle', fontsize='32', style='filled')

        if node.active:
            dot.node(str(node.key), label=str(node.key), fontsize='48', fillcolor='lightblue', fontcolor='black')
        else:
            dot.node(str(node.key), label=str(node.key), fontsize='48', fillcolor='coral', fontcolor='black')

        if parent is not None:
            dot.edge(str(parent.key), str(node.key))

        if node.left:
            dot = self.generate_dot(node.left, dot, node)

        if node.right:
            dot = self.generate_dot(node.right, dot, node)

        return dot

    def visualize_tree(self):
        """Visualize the pyramid-shaped tree using Graphviz."""
        dot = self.generate_dot()
        dot.attr(rankdir='UD')  # Layout the tree from top to bottom
        dot.attr(size='1000')  # Adjust the size attribute to zoom in on the graph
        # dot.view()


if __name__ == "__main__":
    tree = WeightedBinaryTree()
    weights_list = [random.uniform(0, 0.0001) for _ in range(2000)]
    tree.build_tree(weights_list)

    tree.deactivate(10, 22, 55, 69, 45, 14, 35, 456, 789, 1456, 1458, 125, 478, 2, 3, 5, 1451)
    # print(tree.get_random_key())

    tree.visualize_tree()
