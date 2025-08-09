from __future__ import annotations
import numpy as np
import itertools
from typing import Any, Callable
from functools import total_ordering
from abc import ABC, abstractmethod


# Total ordering is used to allow for ordering of nodes by their ordering_key
# This is important for the ordering of the nodes in the graph
@total_ordering
class Node(ABC):
    # This id generator is used to assign unique ids to each node evry time a new node is created.
    _uid_generator = itertools.count()

    def __init__(self, name: str = "", ordering_key: int = None) -> None:
        """
        :param name: name of node
        """
        self.uid = next(Node._uid_generator)
        self.name = name if name else str(self.uid)
        self.ordering_key = ordering_key if ordering_key is not None else str(self.uid)
        # Keys as senders uid
        self.neighbors: dict[int, Node] = {}  
        # Keys as senders uid, values as messages (Any is used to allow for any type of message)
        self.received_messages: dict[int, Any] = {}  

    # Register a neighbor node 
    def register_neighbor(self, neighbor: Node) -> None:
        self.neighbors[neighbor.uid] = neighbor

    # Get neighbors of this node
    def get_neighbors(self) -> list[int]:
        return list(self.neighbors.keys())

    # Assign a message to the node
    def receive_messages(self) -> None:
        for node_id, node in self.neighbors.items():
            self.received_messages[node_id] = node.message(self.uid)
    
    # Return the name of the node
    def __str__(self) -> str:
        return self.name
    
    # This function is used to generate massages to be passed on the graph
    @abstractmethod
    def message(self, requester_uid: int) -> Any:
        pass

    # This function is used to initialize the node
    @abstractmethod
    def initialize(self):
        pass

    def __hash__(self):
        return self.uid

    def __eq__(self, other):
        if not isinstance(other, Node):
            return NotImplemented
        return self.ordering_key == other.ordering_key

    def __lt__(self, other):
        if not isinstance(other, Node):
            return NotImplemented
        return self.ordering_key < other.ordering_key


# This class is used to represent a Factor Node
class CNode(Node):

    # Initializes the massages received by the node
    # Normally this is set to 0 or 1
    def initialize(self):
        self.received_messages = {node_uid: 0 for node_uid in self.neighbors}

    # Generate the message by using the phi function
    def message(self, requester_uid: int) -> np.float_:
        def phi(x):
            return -np.log(np.tanh(x/2))
        q = np.array([msg for uid, msg in self.received_messages.items() if uid != requester_uid])
        return np.prod(np.sign(q))*phi(np.sum(phi(np.absolute(q))))

# This class is used to represent a Variable Node
class VNode(Node):
    def __init__(self, channel_model: Callable, ordering_key: int, name: str = ""):
        """
        :param channel_model: a function which receives channel outputs and returns relevant message
        :param ordering_key: used to order nodes per their order in the parity check matrix
        :param name: optional name of node
        """
        # 
        self.channel_model = channel_model
        self.channel_symbol: int = None  # currently assuming hard channel symbols
        self.channel_llr: np.float_ = None
        super().__init__(name, ordering_key)

    def initialize(self, channel_symbol):
        self.channel_symbol = channel_symbol
        self.channel_llr = self.channel_model(channel_symbol)
        self.received_messages = {node_uid: 0 for node_uid in self.neighbors}

    def message(self, requester_uid: int) -> np.float_:
        return self.channel_llr + np.sum(
            [msg for uid, msg in self.received_messages.items() if uid != requester_uid]
        )

    def estimate(self) -> np.float_:
        return self.channel_llr + np.sum(list(self.received_messages.values()))