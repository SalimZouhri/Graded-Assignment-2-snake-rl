"""
store all the agents here
"""
from replay_buffer import ReplayBuffer, ReplayBufferNumpy
import numpy as np
import time
import pickle
from collections import deque
import json
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

def huber_loss(y_true, y_pred, delta=1):
    error = y_true - y_pred
    abs_error = torch.abs(error)
    quad_error = 0.5 * error ** 2
    lin_error = delta * (abs_error - 0.5 * delta)
    return torch.where(abs_error < delta, quad_error, lin_error)

def mean_huber_loss(y_true, y_pred, delta=1):
    return torch.mean(huber_loss(y_true, y_pred, delta))

class DQNNetwork(nn.Module):
    def __init__(self, board_size, n_frames, n_actions, model_config):
        super(DQNNetwork, self).__init__()
        self.conv_layers = nn.ModuleList()
        self.dense_layers = nn.ModuleList()
        in_channels = n_frames
        current_size = board_size
        dense_units = []
        
        for layer_name in sorted(model_config['model'].keys()):
            layer_config = model_config['model'][layer_name]
            if 'Conv2D' in layer_name:
                filters = layer_config['filters']
                kernel_size = tuple(layer_config['kernel_size'])
                padding = layer_config.get('padding', 'valid')
                padding_val = kernel_size[0] // 2 if padding == 'same' else 0
                self.conv_layers.append(nn.Conv2d(in_channels, filters, kernel_size, padding=padding_val))
                in_channels = filters
                if padding == 'valid':
                    current_size = current_size - kernel_size[0] + 1
            elif 'Dense' in layer_name:
                units = layer_config['units']
                dense_units.append(units)
        
        conv_output_size = current_size * current_size * in_channels
        dense_input = conv_output_size
        for units in dense_units:
            self.dense_layers.append(nn.Linear(dense_input, units))
            dense_input = units
        
        self.final_layer = nn.Linear(dense_input, n_actions)
    
    def forward(self, x):
        for conv in self.conv_layers:
            x = F.relu(conv(x))
        x = x.view(x.size(0), -1)
        for dense in self.dense_layers:
            x = F.relu(dense(x))
        x = self.final_layer(x)
        return x

class Agent():
    """Base class for all agents
    This class extends to the following classes
    DeepQLearningAgent

    Attributes
    ----------
    _board_size : int
        Size of board, keep greater than 6 for useful learning
        should be the same as the env board size
    _n_frames : int
        Total frames to keep in history when making prediction
        should be the same as env board size
    _buffer_size : int
        Size of the buffer, how many examples to keep in memory
        should be large for DQN
    _n_actions : int
        Total actions available in the env, should be same as env
    _gamma : float
        Reward discounting to use for future rewards, useful in policy
        gradient, keep < 1 for convergence
    _use_target_net : bool
        If use a target network to calculate next state Q values,
        necessary to stabilise DQN learning
    _input_shape : tuple
        Tuple to store individual state shapes
    _board_grid : Numpy array
        A square filled with values from 0 to board size **2,
        Useful when converting between row, col and int representation
    _version : str
        model version string
    """
    def __init__(self, board_size=10, frames=2, buffer_size=10000,
                 gamma=0.99, n_actions=3, use_target_net=True,
                 version=''):
        """ initialize the agent

        Parameters
        ----------
        board_size : int, optional
            The env board size, keep > 6
        frames : int, optional
            The env frame count to keep old frames in state
        buffer_size : int, optional
            Size of the buffer, keep large for DQN
        gamma : float, optional
            Agent's discount factor, keep < 1 for convergence
        n_actions : int, optional
            Count of actions available in env
        use_target_net : bool, optional
            Whether to use target network, necessary for DQN convergence
        version : str, optional except NN based models
            path to the model architecture json
        """
        self._board_size = board_size
        self._n_frames = frames
        self._buffer_size = buffer_size
        self._n_actions = n_actions
        self._gamma = gamma
        self._use_target_net = use_target_net
        self._input_shape = (self._board_size, self._board_size, self._n_frames)
        # reset buffer also initializes the buffer
        self.reset_buffer()
        self._board_grid = np.arange(0, self._board_size**2)\
                             .reshape(self._board_size, -1)
        self._version = version

    def get_gamma(self):
        """Returns the agent's gamma value

        Returns
        -------
        _gamma : float
            Agent's gamma value
        """
        return self._gamma

    def reset_buffer(self, buffer_size=None):
        """Reset current buffer 
        
        Parameters
        ----------
        buffer_size : int, optional
            Initialize the buffer with buffer_size, if not supplied,
            use the original value
        """
        if(buffer_size is not None):
            self._buffer_size = buffer_size
        self._buffer = ReplayBufferNumpy(self._buffer_size, self._board_size, 
                                    self._n_frames, self._n_actions)

    def get_buffer_size(self):
        """Get the current buffer size
        
        Returns
        -------
        buffer size : int
            Current size of the buffer
        """
        return self._buffer.get_current_size()

    def add_to_buffer(self, board, action, reward, next_board, done, legal_moves):
        """Add current game step to the replay buffer

        Parameters
        ----------
        board : Numpy array
            Current state of the board, can contain multiple games
        action : Numpy array or int
            Action that was taken, can contain actions for multiple games
        reward : Numpy array or int
            Reward value(s) for the current action on current states
        next_board : Numpy array
            State obtained after executing action on current state
        done : Numpy array or int
            Binary indicator for game termination
        legal_moves : Numpy array
            Binary indicators for actions which are allowed at next states
        """
        self._buffer.add_to_buffer(board, action, reward, next_board, 
                                   done, legal_moves)

    def save_buffer(self, file_path='', iteration=None):
        """Save the buffer to disk

        Parameters
        ----------
        file_path : str, optional
            The location to save the buffer at
        iteration : int, optional
            Iteration number to tag the file name with, if None, iteration is 0
        """
        if(iteration is not None):
            assert isinstance(iteration, int), "iteration should be an integer"
        else:
            iteration = 0
        with open("{}/buffer_{:04d}".format(file_path, iteration), 'wb') as f:
            pickle.dump(self._buffer, f)

    def load_buffer(self, file_path='', iteration=None):
        """Load the buffer from disk
        
        Parameters
        ----------
        file_path : str, optional
            Disk location to fetch the buffer from
        iteration : int, optional
            Iteration number to use in case the file has been tagged
            with one, 0 if iteration is None

        Raises
        ------
        FileNotFoundError
            If the requested file could not be located on the disk
        """
        if(iteration is not None):
            assert isinstance(iteration, int), "iteration should be an integer"
        else:
            iteration = 0
        with open("{}/buffer_{:04d}".format(file_path, iteration), 'rb') as f:
            self._buffer = pickle.load(f)

    def _point_to_row_col(self, point):
        """Covert a point value to row, col value
        point value is the array index when it is flattened

        Parameters
        ----------
        point : int
            The point to convert

        Returns
        -------
        (row, col) : tuple
            Row and column values for the point
        """
        return (point//self._board_size, point%self._board_size)

    def _row_col_to_point(self, row, col):
        """Covert a (row, col) to value
        point value is the array index when it is flattened

        Parameters
        ----------
        row : int
            The row number in array
        col : int
            The column number in array
        Returns
        -------
        point : int
            point value corresponding to the row and col values
        """
        return row*self._board_size + col

class DeepQLearningAgent(Agent):
    def __init__(self, board_size=10, frames=4, buffer_size=10000,
                 gamma=0.99, n_actions=3, use_target_net=True,
                 version=''):
        Agent.__init__(self, board_size=board_size, frames=frames, buffer_size=buffer_size,
                 gamma=gamma, n_actions=n_actions, use_target_net=use_target_net,
                 version=version)
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._optimizer = None
        self.reset_models()

    def reset_models(self):
        self._model = self._agent_model()
        if(self._use_target_net):
            self._target_net = self._agent_model()
            self.update_target_net()
        self._optimizer = optim.RMSprop(self._model.parameters(), lr=0.0005)

    def _prepare_input(self, board):
        if isinstance(board, torch.Tensor):
            return board
        if(board.ndim == 3):
            board = board.reshape((1,) + self._input_shape)
        board = self._normalize_board(board.copy())
        board_tensor = torch.FloatTensor(board).to(self._device)
        if len(board_tensor.shape) == 4 and board_tensor.shape[3] == self._n_frames:
            board_tensor = board_tensor.permute(0, 3, 1, 2)
        return board_tensor

    def _get_model_outputs(self, board, model=None):
        if isinstance(board, np.ndarray):
            board = self._prepare_input(board)
        if model is None:
            model = self._model
        model.eval()
        with torch.no_grad():
            model_outputs = model(board)
        return model_outputs.cpu().numpy()

    def _normalize_board(self, board):
        """Normalize the board before input to the network
        
        Parameters
        ----------
        board : Numpy array
            The board state to normalize

        Returns
        -------
        board : Numpy array
            The copy of board state after normalization
        """
        # return board.copy()
        # return((board/128.0 - 1).copy())
        return board.astype(np.float32)/4.0

    def move(self, board, legal_moves, value=None):
        model_outputs = self._get_model_outputs(board, self._model)
        return np.argmax(np.where(legal_moves==1, model_outputs, -np.inf), axis=1)

    def _agent_model(self):
        with open('model_config/{:s}.json'.format(self._version), 'r') as f:
            m = json.loads(f.read())
        model = DQNNetwork(self._board_size, self._n_frames, self._n_actions, m)
        return model.to(self._device)

    def set_weights_trainable(self):
        for param in self._model.parameters():
            param.requires_grad = False
        for param in self._model.final_layer.parameters():
            param.requires_grad = True
        if len(self._model.dense_layers) > 0:
            for param in self._model.dense_layers[-1].parameters():
                param.requires_grad = True


    def get_action_proba(self, board, values=None):
        """Returns the action probability values using the DQN model

        Parameters
        ----------
        board : Numpy array
            Board state on which to calculate action probabilities
        values : None, optional
            Kept for consistency with other agent classes
        
        Returns
        -------
        model_outputs : Numpy array
            Action probabilities, shape is board.shape[0] * n_actions
        """
        model_outputs = self._get_model_outputs(board, self._model)
        # subtracting max and taking softmax does not change output
        # do this for numerical stability
        model_outputs = np.clip(model_outputs, -10, 10)
        model_outputs = model_outputs - model_outputs.max(axis=1).reshape((-1,1))
        model_outputs = np.exp(model_outputs)
        model_outputs = model_outputs/model_outputs.sum(axis=1).reshape((-1,1))
        return model_outputs

    def save_model(self, file_path='', iteration=None):
        if(iteration is not None):
            assert isinstance(iteration, int), "iteration should be an integer"
        else:
            iteration = 0
        torch.save(self._model.state_dict(), "{}/model_{:04d}.pth".format(file_path, iteration))
        if(self._use_target_net):
            torch.save(self._target_net.state_dict(), "{}/model_{:04d}_target.pth".format(file_path, iteration))

    def load_model(self, file_path='', iteration=None):
        if(iteration is not None):
            assert isinstance(iteration, int), "iteration should be an integer"
        else:
            iteration = 0
        try:
            self._model.load_state_dict(torch.load("{}/model_{:04d}.pth".format(file_path, iteration), map_location=self._device))
            if(self._use_target_net):
                self._target_net.load_state_dict(torch.load("{}/model_{:04d}_target.pth".format(file_path, iteration), map_location=self._device))
        except FileNotFoundError:
            pass

    def print_models(self):
        print('Training Model')
        print(self._model)
        if(self._use_target_net):
            print('Target Network')
            print(self._target_net)

    def train_agent(self, batch_size=32, num_games=1, reward_clip=False):
        s, a, r, next_s, done, legal_moves = self._buffer.sample(batch_size)
        if(reward_clip):
            r = np.sign(r)
        
        current_model = self._target_net if self._use_target_net else self._model
        next_model_outputs = self._get_model_outputs(next_s, current_model)
        
        discounted_reward = r + \
            (self._gamma * np.max(np.where(legal_moves==1, next_model_outputs, -np.inf), 
                                  axis = 1).reshape(-1, 1)) * (1-done)
        
        s_tensor = self._prepare_input(s)
        target = self._get_model_outputs(s)
        target = (1-a)*target + a*discounted_reward
        target_tensor = torch.FloatTensor(target).to(self._device)
        
        self._model.train()
        self._optimizer.zero_grad()
        output = self._model(s_tensor)
        loss = mean_huber_loss(target_tensor, output)
        loss.backward()
        self._optimizer.step()
        
        return loss.item()

    def update_target_net(self):
        if(self._use_target_net):
            self._target_net.load_state_dict(self._model.state_dict())

    def compare_weights(self):
        model_state = self._model.state_dict()
        target_state = self._target_net.state_dict()
        for key in model_state:
            if torch.equal(model_state[key], target_state[key]):
                print('{}: Match'.format(key))
            else:
                print('{}: Mismatch'.format(key))

    def copy_weights_from_agent(self, agent_for_copy):
        assert isinstance(agent_for_copy, self), "Agent type is required for copy"
        self._model.load_state_dict(agent_for_copy._model.state_dict())
        if hasattr(agent_for_copy, '_target_net') and self._use_target_net:
            self._target_net.load_state_dict(agent_for_copy._target_net.state_dict())
