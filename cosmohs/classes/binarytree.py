import random
from graphviz import Digraph


class Node:
    def __init__(self, new_key, new_value, left=None, right=None, parent=None):
        """Constructor for Node."""
        self.key = new_key  # unique identifier for node
        self.value = new_value  # weight associated with node
        self.active = True  # status of node (active / inactive)
        self.permanent_deactivated = False  # Permanent deactivation, cannot be activated anymore
        self.weight = new_value  # overall weight of node (own value + children's weight)
        self.parent = parent  # parent node reference
        self.left = left  # left child node reference
        self.right = right  # right child node reference


class WeightedBinaryTree:
    def __init__(self):
        """Constructor for WeightedBinaryTree."""
        self.root = None  # root node reference
        self.active_count = 0
        self.nodes = {}

    def build_tree(self, weights):
        keys_and_weights = list(enumerate(weights))
        random.shuffle(keys_and_weights)  # Shuffle keys and weights
        for key, weight in keys_and_weights:
            self.insert(key, weight)

    def insert(self, new_key, new_value):
        """Public method to insert a new node."""
        if self.root is None:  # if tree is empty
            self.root = Node(new_key, new_value)
            self.nodes[new_key] = self.root
        else:  # if tree is not empty
            self._insert(self.root, new_key, new_value)
        self.active_count += 1

    def _insert(self, node, new_key, new_value):
        """Private method to find the correct location and insert the node."""
        if new_key < node.key:  # if new_key of new node is less, insert into left subtree
            if node.left is None:  # if left child does not exist
                node.left = Node(new_key, new_value, parent=node)
                self.nodes[new_key] = node.left

                self._update_weights(node.left)
            else:
                self._insert(node.left, new_key, new_value)
        else:  # if new_key of new node is greater or equal, insert into right subtree
            if node.right is None:  # if right child does not exist
                node.right = Node(new_key, new_value, parent=node)
                self._update_weights(node.right)
                self.nodes[new_key] = node.right
            else:
                self._insert(node.right, new_key, new_value)

    def _update_weights(self, node):
        """Private method to update the weights after a node has been inserted."""
        while node:  # traverse upwards to root
            node.weight = (node.value if node.active else 0) + \
                          (node.left.weight if node.left else 0) + \
                          (node.right.weight if node.right else 0)
            node = node.parent  # go to parent node

    def deactivate(self, *keys, permanent=False):
        """Public method to deactivate one or more nodes."""
        for key in keys:
            if key not in self.nodes:
                continue
            node = self.nodes[key]
            if not node:
                raise ValueError(f"Node with key {key} not found.")
            if not node.active:
                continue
            else:
                node.active = False
                if permanent:
                    node.permanent_deactivated = True
                self._update_weights(node)
                self.active_count -= 1

    def activate(self, *keys):
        """Public method to activate one or more nodes."""
        for key in keys:
            if key not in self.nodes:
                continue
            node = self.nodes[key]
            if not node:
                raise ValueError(f"Node with key {key} not found.")
            if node.active or node.permanent_deactivated:  # Check if node is permanently deactivated
                continue
            else:
                node.active = True
                self._update_weights(node)
                self.active_count += 1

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
        dot.view()


if __name__ == "__main__":
    tree = WeightedBinaryTree()
    weights_list = [random.uniform(0, 0.0001) for _ in range(100)]
    tree.build_tree(weights_list)

    tree.deactivate(*range(10, 100), permanent=True)
    print(tree.get_random_key())

    # tree.visualize_tree()
