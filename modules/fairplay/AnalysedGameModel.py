from default_imports import *

from conf.ConfigWrapper import ConfigWrapper

import numpy as np
import logging
import os
import tensorflow as tf

from random import shuffle
from math import ceil

from modules.game.AnalysedGame import GameAnalysedGame

from keras.models import load_model, Model
from keras.layers import Dropout, Embedding, Reshape, Dense, LSTM, Input, concatenate, Conv1D, Flatten
from keras.optimizers import Adam

# Model is already imported from keras.models

from numpy import ndarray

GamePrediction = NewType('GamePrediction', int)
MovePrediction = NewType('MovePrediction', int)

WeightedMovePrediction = NewType('WeightedMovePrediction', int)
WeightedGamePrediction = NewType('WeightedGamePrediction', int)

class AnalysedGamePrediction(NamedTuple('AnalysedGamePrediction', [
        ('game', GamePrediction),
        ('lstmMoves', List[MovePrediction]),
        ('isolatedMoves', List[MovePrediction])
    ])):
    @staticmethod
    def fromTensor(tensor, length: int):
        # In Keras 3, model outputs are lists of arrays - convert if needed
        # tensor is a list of 3 outputs: [main_output, lstm_move_output, isolated_move_output]
        main_out = np.asarray(tensor[0]).flatten()
        lstm_out = np.asarray(tensor[1]).flatten()
        isolated_out = np.asarray(tensor[2]).flatten()
        
        return AnalysedGamePrediction(
            game = int(100*float(main_out[0])),
            lstmMoves = [int(100*float(i)) for i in lstm_out[:length]],
            isolatedMoves = [int(100*float(i)) for i in isolated_out[:length]])

    def weightedMovePredictions(self) -> List[WeightedMovePrediction]:
        return [int(0.5*(l + i)) for l, i in zip(self.lstmMoves, self.isolatedMoves)]
    
    def weightedGamePrediction(self) -> WeightedGamePrediction:
        moveActivations = sorted(self.weightedMovePredictions(), reverse=True)
        moveActivationsLen = len(moveActivations)
        if moveActivationsLen == 0:
            return 0

        above80 = [i for i in moveActivations if i > 80]
        highest = (sum(above80) / len(above80)) if above80 else 0.0
        n_x = ceil(0.3 * moveActivationsLen)
        n_y = ceil(0.9 * moveActivationsLen)
        topX = sum(moveActivations[:n_x]) / n_x
        topY = sum(moveActivations[:n_y]) / n_y

        return int((highest + topX + topY) / 3.0)

class AnalysedGameModel:
    def __init__(self, config: ConfigWrapper, newmodel: bool = False):
        self.config = config
        self.model = self.createModel(newmodel)
        model = self.model

        @tf.function(
            input_signature=[
                tf.TensorSpec(shape=(None, 60, 13), dtype=tf.float32),
                tf.TensorSpec(shape=(None, 60, 1), dtype=tf.float32),
            ],
            reduce_retracing=True,
        )
        def _infer_fn(x0, x1):
            return model([x0, x1], training=False)

        self._infer_fn = _infer_fn
        # Warm up compiled graph once at load time so first request has zero tracing delay.
        _ = self._infer_fn(
            np.zeros((1, 60, 13), dtype=np.float32),
            np.zeros((1, 60, 1), dtype=np.float32),
        )
    
    def createModel(self, newmodel: bool = False) -> Model:
        model_path = self.config["model analysed file"]
        if os.path.isfile(model_path) and not newmodel:
            logging.debug("model already exists, opening from file")
            # Load with compile=False to avoid deprecated 'lr' parameter issue in Keras 3
            m = load_model(model_path, compile=False)
            # Recompile with new optimizer
            m.compile(optimizer=Adam(learning_rate=0.0001), loss='binary_crossentropy', metrics=['accuracy'])
            return m
        logging.debug('model does not exist, building from scratch')
        inputGame = Input(shape=(60, 13), dtype='float32', name='game_input')
        pieceType = Input(shape=(60, 1), dtype='float32', name='piece_type')

        pieceEmbed = Embedding(input_dim=7, output_dim=8)(pieceType)
        rshape = Reshape((60,8))(pieceEmbed)

        concats = concatenate(inputs=[inputGame, rshape])

        # Merge embeddings

        ### Conv Net Block of Siamese Network
        conv1 = Conv1D(filters=64, kernel_size=3, activation='relu')(concats)
        dense1 = Dense(32, activation='relu')(conv1)
        conv2 = Conv1D(filters=64, kernel_size=5, activation='relu')(dense1)
        dense2 = Dense(32, activation='sigmoid')(conv2)
        conv3 = Conv1D(filters=64, kernel_size=10, activation='relu')(dense2)
        dense3 = Dense(16, activation='relu')(conv3)
        dense4 = Dense(8, activation='sigmoid')(dense3)

        f = Flatten()(dense4)
        dense5 = Dense(64, activation='relu')(f)
        convNetOutput = Dense(16, activation='sigmoid')(dense5)


        ### LSTM Block of Siamese Network
        # merge move stats with move options
        c1 = Conv1D(filters=128, kernel_size=5, name='conv1')(concats)

        # analyse all the moves and come to a decision about the game
        l1 = LSTM(128, return_sequences=True)(c1)
        l2 = LSTM(128, return_sequences=True, activation='sigmoid')(l1)

        c2 = Conv1D(filters=64, kernel_size=10, name='conv2')(l2)

        l3 = LSTM(64, return_sequences=True)(c2)
        l4 = LSTM(32, return_sequences=True, activation='sigmoid', name='position_words')(l3)
        l5 = LSTM(32)(l4)
        l6 = Dense(16, activation='sigmoid', name='game_word')(l5)
        d4 = Dropout(0.3)(l6)

        s1 = Dense(16, activation='sigmoid')(l4)
        lstmMove = Dense(1, activation='sigmoid', name='lstm_move_output')(s1)

        # isolated consideration of move blocks

        mi1 = Dense(64, activation='relu')(c1)
        mi2 = Dense(16, activation='relu')(mi1)
        isolatedMove = Dense(1, activation='sigmoid', name='isolated_move')(mi2)


        mergeLSTMandConv = concatenate([d4, convNetOutput])
        denseOut1 = Dense(16, activation='sigmoid')(mergeLSTMandConv)
        mainOutput = Dense(1, activation='sigmoid', name='main_output')(denseOut1)

        model = Model(inputs=[inputGame, pieceType], outputs=[mainOutput, lstmMove, isolatedMove])

        model.compile(optimizer=Adam(lr=0.0001),
            loss='binary_crossentropy',
            loss_weights=[1., 0.3, 0.2],
            metrics=['accuracy'])
        return model

    def predict(self, gameAnalysedGames: List[GameAnalysedGame]) -> List[Opt[AnalysedGamePrediction]]:
        if not gameAnalysedGames:
            return []

        results: List[Opt[AnalysedGamePrediction]] = [None] * len(gameAnalysedGames)
        valid_indices: List[int] = []
        valid_x0 = []
        valid_x1 = []

        for idx, ag in enumerate(gameAnalysedGames):
            t = ag.tensor()
            if t is not None:
                valid_indices.append(idx)
                valid_x0.append(t[0])
                valid_x1.append(t[1])

        if not valid_indices:
            return results

        batch_size = 256
        total_valid = len(valid_indices)
        for start in range(0, total_valid, batch_size):
            end = min(start + batch_size, total_valid)
            x0 = np.asarray(valid_x0[start:end], dtype=np.float32)
            x1 = np.asarray(valid_x1[start:end], dtype=np.float32)
            out = self._infer_fn(x0, x1)
            main_batch = np.asarray(out[0])
            lstm_batch = np.asarray(out[1])
            iso_batch = np.asarray(out[2])

            for k, orig_idx in enumerate(valid_indices[start:end]):
                length = gameAnalysedGames[orig_idx].length()
                results[orig_idx] = AnalysedGamePrediction(
                    game=int(100 * float(main_batch[k].flat[0])),
                    lstmMoves=[int(100 * float(v)) for v in lstm_batch[k].flat[:length]],
                    isolatedMoves=[int(100 * float(v)) for v in iso_batch[k].flat[:length]],
                )

        return results

    def saveModel(self):
        self.model.save(self.config["model analysed file"])