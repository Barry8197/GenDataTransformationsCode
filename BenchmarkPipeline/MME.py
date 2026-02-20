import os

import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F

# Define the merge operation setup
def merge_dfs(left_df, right_df):
    # Merging on 'key' and expanding with 'how=outer' to include all records
    return pd.merge(left_df, right_df, left_index=True, right_index=True, how='outer')

class Encoder(torch.nn.Module):
    '''
    PyTorch class specififying encoder of variable input and hidden dims
    The forward function returns both hidden (encoded) and decoded (output). 
    The function of this class is to perform dimensionality reduction on omic data.
    '''
    def __init__(self , input_dim , output_dim):
        super().__init__()
        
        self.encoder = nn.ModuleList()
        self.norm   = nn.ModuleList()
    
        self.encoder.extend([
            nn.Linear(input_dim , 32)
        ])
        
        self.norm.extend([
            nn.BatchNorm1d(32)
        ])
        
        self.decoder = torch.nn.Sequential(
            nn.Linear(32, output_dim),
        )
        
        self.drop = nn.Dropout(0.5) 

    def forward(self, x):
        encoded = x
        encoded = self.encoder[0](encoded)
        encoded = self.drop(encoded)
        encoded = self.norm[0](encoded)
            
        decoded = self.decoder(encoded)
        
        return encoded , decoded 
    
class MME(nn.Module):
    def __init__(self, input_dims, decoder_dim , hidden_feats , num_classes):
        
        super().__init__()
        
        self.encoder_dims = nn.ModuleList()
        self.nnlayers = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        self.num_layers = len(hidden_feats) + 1
        self.input_dims = input_dims
        self.hidden_feats = hidden_feats
        self.num_classes = num_classes

        # GCN with Encoder reduced dim input and pooling scheme
        
        for modality in range(len(input_dims)):  # excluding the input layer
            self.encoder_dims.append(Encoder(input_dims[modality], decoder_dim))
        
        for layers in range(self.num_layers) :
            if layers < self.num_layers -1 and self.num_layers != 1 :
                if layers == 0 : 
                    self.nnlayers.append(
                        nn.Linear(decoder_dim , hidden_feats[layers])
                    )
                else :
                    self.nnlayers.append(
                        nn.Linear(hidden_feats[layers-1], hidden_feats[layers])
                    )
                self.batch_norms.append(nn.BatchNorm1d(hidden_feats[layers]))
            elif self.num_layers == 1 : 
                self.nnlayers.append(
                    nn.Linear(decoder_dim, num_classes)
                )
                
            else : 
                self.nnlayers.append(
                    nn.Linear(hidden_feats[layers-1], num_classes)
                )
                
        self.drop = nn.Dropout(0.5)

    def forward(self, h):
        # list of hidden representation at each layer (including the input layer)
        
        prev_dim = 0
        node_features = 0

        for i , (Encoder , dim) in enumerate(zip(self.encoder_dims , self.input_dims)) : 

            x = h[: , prev_dim:dim+prev_dim]
            n = x.shape[0]
            nan_rows = torch.isnan(x).any(dim=1)
            encoded , decoded = Encoder(x[~nan_rows])

            imputed_idx = torch.where(nan_rows)[0]
            reindex = list(range(n))
            for imp_idx in imputed_idx :
                reindex.insert(imp_idx, reindex[-1])  # Insert the last index at the desired position
                del reindex[-1]

            decoded_imputed = torch.concat([decoded , torch.median(decoded, dim=0).values.repeat(n).reshape(n , decoded.shape[1])])[reindex]

            node_features += decoded_imputed
            
            prev_dim += dim

        h = node_features/(i+1)
        
        for l , layer in enumerate(self.nnlayers) : 
            h = layer(h)
            if l != len(self.nnlayers) - 1:
                h = F.relu(h)
                h = self.batch_norms[l](h)
                h = self.drop(h)
            
        return h