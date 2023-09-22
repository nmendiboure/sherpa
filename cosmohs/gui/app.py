import dash
import os
import base64
import pickle
import copy
import numpy as np
import pandas as pd
from os.path import join, dirname, exists
from itertools import product
from multiprocessing import Pool, cpu_count
import dash_bootstrap_components as dbc
from dash import html, dcc
from dash.dependencies import Input, Output, State

import preprocess.create_index as idx
from utils.regex import find_kmers_index
from classes.genome import Genome


app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP, 'assets/style.css'])
app.config.suppress_callback_exceptions = True

DATA_DIRECTORY = join(dirname(dirname(os.getcwd())), "data")
INPUTS_DIRECTORY = join(DATA_DIRECTORY, "inputs")
INDEX_DIRECTORY = join(INPUTS_DIRECTORY, "index")
MATRIX_DIRECTORY = join(INPUTS_DIRECTORY, "matrix")
TEMPORARY_DIRECTORY = join(DATA_DIRECTORY, "__cache__")

RAD51_SEQ = {}


chr_lengths = {
    1: 230218, 2: 813184, 3: 316620, 4: 1531933, 5: 576874, 6: 270161, 7: 1090940, 8: 562643,
    9: 439888, 10: 745751, 11: 666816, 12: 1078177, 13: 924431, 14: 784333, 15: 1091291, 16: 948066
}


def save_file(name, content):
    """Decode and store a file uploaded with Plotly Dash."""
    data = content.encode("utf8").split(b";base64,")[1]
    if not os.path.exists(TEMPORARY_DIRECTORY):
        os.makedirs(TEMPORARY_DIRECTORY)
    with open(os.path.join(TEMPORARY_DIRECTORY, name), "wb") as fp:
        fp.write(base64.decodebytes(data))


def uploaded_files():
    """List the files in the upload directory."""
    files = []
    for filename in os.listdir(TEMPORARY_DIRECTORY):
        path = os.path.join(TEMPORARY_DIRECTORY, filename)
        if os.path.isfile(path):
            files.append(filename)
    return files


app.layout = dbc.Container([
    dbc.Row(
        dbc.Col(
            html.H1('Micro-Homologies Manager'),
            width={'size': 10},
            style={'text-align': 'center', 'margin-top': '50px', 'margin-bottom': '50px'}
        )
    ),

    dbc.Row([
        dbc.Col([
            dcc.Upload(
                id="upload-data",
                children=html.Div(["Drag and drop or click to select a file to upload."]),
                style={
                    "width": "100%",
                    "height": "80px",
                    "lineHeight": "80px",
                    "borderWidth": "2px",
                    "borderStyle": "dashed",
                    "borderRadius": "20px",
                    "textAlign": "center",
                    "margin": "10px",
                },
                multiple=True,
            ),
        ], width=6),

        dbc.Col([
            html.Button(
                id="clear-list",
                className="btn btn-danger",
                children="Clear List",
            )
        ], width=2,  style={'margin-top': '25px', 'margin-left': '40px'}),

        dbc.Col([
            html.Label("Specify CPU numbers :", style={'margin-bottom': '10px'}),
            dcc.Dropdown(
                id='cpu-dropdown',
                options=list(map(lambda x: {'label': x, 'value': x}, range(1, cpu_count() + 1))),
                value=1,
                placeholder="cpu count",
                multi=False
            )
        ], width=2, style={'margin-left': '20px'}),
    ], style={'margin-bottom': '50px'}),



    # CARD 1
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader(
                    dbc.Row([
                        dbc.Col([
                            html.Label(' 1. FULL GENOME INDEXING',
                                       style={'font-size': '14px', 'font-weight': 'bold'}),
                        ], width=10),

                        dbc.Col([
                            html.Button(
                                id="full-kmers-indexing-button",
                                children="Submit",
                                style={
                                    "background-color": "#2f99c0",
                                    "color": "#fff",
                                    "border": "none",
                                    "padding": "4px 4px",
                                    "font-size": "14px",
                                    "border-radius": "5px",
                                    "cursor": "pointer",
                                    "width": "100%",
                                }
                            )
                        ], width=2),
                    ])
                ),

                dbc.CardBody([
                    dbc.Row([
                        dbc.Col([
                            dcc.Dropdown(
                                id='genome-dropdown',
                                options=[],
                                value=None,
                                placeholder="Select genome fasta file",
                                multi=False
                            )
                        ]),
                    ], style={'margin-bottom': '20px'}),

                    dbc.Row([
                        dbc.Col([
                            html.Label("Select a kmer size :",
                                       style={'foot-size': '12px', 'margin-bottom': '10px'}),
                            dcc.Slider(
                                id='kmer-size-slider',
                                min=3,
                                max=15,
                                step=1,
                                value=8,
                                marks={i: str(i) for i in [3, 8, 15]},
                                included=False,
                            ),
                        ]),
                    ], style={'margin-bottom': '20px'}),

                    dbc.Row([
                        dbc.Col([
                            html.Div(id='kmer-size-slider-output', style={'font-size': '14px'}),
                        ]),
                    ], style={'margin-bottom': '20px'}),

                    dbc.Row([
                        dbc.Col([
                            html.Div(id='full-kmers-indexing-output', style={'font-size': '14px'}),
                        ]),
                    ], style={'margin-bottom': '20px'}),
                ]),
            ]),
        ], width=6),

        # CARD 2
        dbc.Col([
            dbc.Card([
                dbc.CardHeader(
                    dbc.Row([
                        dbc.Col([
                            html.Label(' 2. FILAMENTS INDEXING',
                                       style={'font-size': '14px', 'font-weight': 'bold'}),
                        ], width=10),

                        dbc.Col([
                            html.Button(
                                id="sub-kmers-indexing-button",
                                children="Submit",
                                style={
                                    "background-color": "#2f99c0",
                                    "color": "#fff",
                                    "border": "none",
                                    "padding": "4px 4px",
                                    "font-size": "14px",
                                    "border-radius": "5px",
                                    "cursor": "pointer",
                                    "width": "100%",
                                }
                            )
                        ], width=2),
                    ])
                ),

                dbc.CardBody([
                    dbc.Row([
                        dbc.Col([
                            dcc.Dropdown(
                                id='full-kmers-index-dropdown',
                                options=[
                                    {'label': pk, 'value': join(INDEX_DIRECTORY, pk)}
                                    for pk in os.listdir(INDEX_DIRECTORY) if len(pk.split('_')) == 2],
                                value=None,
                                placeholder="Select the full kmers index on genome",
                                multi=False
                            )
                        ]),
                    ], style={'margin-bottom': '20px'}),

                    dbc.Row([
                        dbc.Col([
                            dcc.Dropdown(
                                id='sequences-file-dropdown',
                                options=[],
                                value=None,
                                placeholder="Select ssDNA-Rad51 sequences file",
                                multi=False
                            )
                        ]),
                        dcc.Store(id='filaments-seq-data', data={}),
                    ], style={'margin-bottom': '20px'}),

                    dbc.Row([
                        dbc.Col([
                            dcc.Dropdown(
                                id='filaments-dropdown',
                                options=[],
                                value=None,
                                placeholder="Select ssDNA-Rad51 filament(s)",
                                multi=True
                            )
                        ]),
                    ], style={'margin-bottom': '20px'}),
                    
                    dbc.Row([
                        dbc.Col([
                            dcc.Checklist(
                                id='select-all-checkbox',
                                options=[{"label": "Select All", "value": "All"}],
                                value=[],
                                inline=True,
                                className='custom-checkbox-label',
                                labelStyle={"margin": "5px"}
                            ),
                        ]),
                    ], style={'margin-bottom': '20px'}),

                    dbc.Row([
                        dbc.Col([
                            html.Div(id='sub-kmers-indexing-output', style={'font-size': '14px'}),
                        ]),
                    ], style={'margin-bottom': '20px'}),
                ]),
            ]),
        ], width=6),
    ], style={'margin-bottom': '50px'}),
    
    dbc.Row([
        # CARD 3
        dbc.Col([
            dbc.Card([
                dbc.CardHeader(
                    dbc.Row([
                        dbc.Col([
                            html.Label(' 3. INDEXES REBINNING',
                                       style={'font-size': '14px', 'font-weight': 'bold'}),
                        ], width=10),

                        dbc.Col([
                            html.Button(
                                id="index-binning-button",
                                children="Submit",
                                style={
                                    "background-color": "#2f99c0",
                                    "color": "#fff",
                                    "border": "none",
                                    "padding": "4px 4px",
                                    "font-size": "14px",
                                    "border-radius": "5px",
                                    "cursor": "pointer",
                                    "width": "100%",
                                }
                            )
                        ], width=2),
                    ])
                ),

                dbc.CardBody([
                    dbc.Row([
                        dbc.Col([
                            dcc.Dropdown(
                                id='filament-index-dropdown',
                                options=[{'label': pk, 'value': join(INDEX_DIRECTORY, pk)}
                                         for pk in os.listdir(INDEX_DIRECTORY) if len(pk.split('_')) == 3],
                                value=None,
                                placeholder="Select ssDNA-Rad51 filament(s) kmers index",
                                multi=True
                            )
                        ]),
                    ], style={'margin-bottom': '20px'}),

                    dbc.Row([
                        dbc.Col([
                            dcc.Checklist(
                                id='select-all-checkbox-2',
                                options=[{"label": "Select All", "value": "All"}],
                                value=[],
                                inline=True,
                                className='custom-checkbox-label',
                                labelStyle={"margin": "5px"}
                            ),
                        ]),
                    ], style={'margin-bottom': '20px'}),

                    dbc.Row([
                        dbc.Col([
                            html.Label("Select binning (in kb):", style={'margin-top': '0px', 'margin-bottom': '10px'}),
                            dcc.Slider(
                                id='binning-slider',
                                min=0,
                                max=100,
                                step=1,
                                value=20,
                                marks={i: str(i) for i in range(0, 101, 10)},
                                included=False,
                            ),
                            html.Div(id='binning-slider-output', style={'margin-top': '10px', 'font-size': '14px'}),
                        ]),
                    ], style={'margin-bottom': '20px'}),

                    dbc.Row([
                        dbc.Col([
                            html.Div(id='index-binning-output', style={'font-size': '14px'}),
                        ]),
                    ], style={'margin-bottom': '20px'}),
                ]),
            ]),
        ], width=6),
    ], style={'margin-bottom': '50px'}),
])


@app.callback(
    Output('kmer-size-slider-output', 'children'),
    [Input('kmer-size-slider', 'value')])
def update_output(value):
    return f'There is a total of {4**value} possible kmers.'


@app.callback(
    Output("genome-dropdown", "options"),
    Output("sequences-file-dropdown", "options"),
    Output("clear-list", "n_clicks"),
    [Input("upload-data", "filename"),
     Input("upload-data", "contents"),
     Input("clear-list", "n_clicks")],
)
def update_cache_folder(uploaded_filenames, uploaded_file_contents, n_clicks):
    if uploaded_filenames is not None and uploaded_file_contents is not None:
        for name, data in zip(uploaded_filenames, uploaded_file_contents):
            save_file(name, data)

    files = uploaded_files()
    if n_clicks is not None:
        if n_clicks > 0:
            for filename in files:
                os.remove(os.path.join(TEMPORARY_DIRECTORY, filename))
            files = []

    n_clicks = 0
    if len(files) == 0:
        return files, files, n_clicks
    else:
        options = []
        for filename in files:
            options.append({'label': filename, 'value': os.path.join(TEMPORARY_DIRECTORY, filename)})
        return options, options, n_clicks


@app.callback(
    [Output('full-kmers-indexing-button', 'n_clicks'),
     Output('full-kmers-indexing-output', 'children')],
    Input('full-kmers-indexing-button', 'n_clicks'),
    [State('genome-dropdown', 'value'),
     State('kmer-size-slider', 'value'),
     State('cpu-dropdown', 'value')]
)
def kmers_index_genome(n_clicks, genome_file, k, cpu):

    if n_clicks == 0 or n_clicks is None:
        return 0, ""
    if genome_file is None:
        return 0, "Please select a valid genome fasta file."

    gnm_name = os.path.basename(genome_file).split(".")[0]
    kmers_index_name = f"{gnm_name}_k{k}.pkl"
    kmers_index_path = join(INDEX_DIRECTORY, kmers_index_name)

    if n_clicks == 1:
        if exists(kmers_index_path):
            return n_clicks, f"kmers index '{kmers_index_name}' already exists. Click again to overwrite."

    genome = Genome(gnm_name)
    genome.read_file(genome_file)

    if not exists(INDEX_DIRECTORY):
        os.makedirs(INDEX_DIRECTORY)

    kmers = idx.generate_kmers(k)
    with Pool(cpu) as p:
        results = p.map(idx.process_kmer, [(ii_kmer, kmer, genome) for ii_kmer, kmer in enumerate(kmers)])

    kmers_table = {kmer: kmer_occ for kmer, kmer_occ in results}
    sorted_kmers_table = dict(sorted(kmers_table.items(), key=lambda x: x[0].lower()))
    with open(kmers_index_path, "wb") as pickle_file:
        pickle.dump(sorted_kmers_table, pickle_file, protocol=pickle.HIGHEST_PROTOCOL)

    return 0, f"Kmers index {kmers_index_name} successfully created."


@app.callback(
    [Output('filaments-dropdown', 'options'),
     Output('filaments-seq-data', 'data')],
    Input('sequences-file-dropdown', 'value')
)
def update_filaments_dropdown(sequences_file):
    if sequences_file is not None:
        df_sequences: pd.DataFrame = pd.read_csv(sequences_file, sep="\t")
        dict_sequences = df_sequences.set_index("name")["sequence"].to_dict()
        options = [{'label': f, 'value': f} for f in dict_sequences.keys()]
        return options, dict_sequences
    return [], {}


@app.callback(
    Output('filaments-dropdown', 'value'),
    Input('select-all-checkbox', 'value'),
    State('filaments-dropdown', 'options'),
)
def update_checklist_filaments_name(all_selected, filament_options):
    if all_selected:
        return [option['value'] for option in filament_options]
    return []


@app.callback(
    Output('filament-index-dropdown', 'value'),
    Input('select-all-checkbox-2', 'value'),
    State('filament-index-dropdown', 'options'),
)
def update_checklist_filaments_index(all_selected, filament_options):
    if all_selected:
        return [option['value'] for option in filament_options]
    return []


@app.callback(
    [Output('sub-kmers-indexing-button', 'n_clicks'),
     Output('sub-kmers-indexing-output', 'children'),
     Output('filament-index-dropdown', 'options')],
    Input('sub-kmers-indexing-button', 'n_clicks'),
    [State('full-kmers-index-dropdown', 'value'),
     State('filaments-dropdown', 'value'),
     State('filaments-seq-data', 'data')]
)
def kmers_index_filaments(n_clicks, full_kmers_index_path, filaments, dict_seq):

    if n_clicks == 0 or n_clicks is None:
        return 0, "", dash.no_update
    if full_kmers_index_path is None:
        return 0, "Please select a valid kmers index on genome file.", dash.no_update
    if len(filaments) == 0:
        return 0, "Please select at least one ssDNA-Rad51 filament.", dash.no_update

    gnm = os.path.basename(full_kmers_index_path).split("_")[0]
    k = int(os.path.basename(full_kmers_index_path).split("_")[1].split(".")[0][1:])
    with open(full_kmers_index_path, "rb") as pickle_file:
        full_kmers_index = pickle.load(pickle_file)

    for fil in filaments:
        seq = dict_seq[fil].lower()
        sub_kmers_array = idx.split_sequence(seq, k)
        sub_kmers_index = {kmer: full_kmers_index[kmer] for kmer in sub_kmers_array}
        pickle_path = join(INDEX_DIRECTORY, f"{fil}_{gnm}_k{k}.pkl")
        if not exists(pickle_path):
            with open(pickle_path, "wb") as pickle_file:
                pickle.dump(sub_kmers_index, pickle_file, protocol=pickle.HIGHEST_PROTOCOL)

    options = [{'label': pk, 'value': join(INDEX_DIRECTORY, pk)}
               for pk in os.listdir(INDEX_DIRECTORY) if len(pk.split('_')) == 3]

    return 0, f"Kmers index for {', '.join(f for f in filaments)} ssDNA-Rad51 filaments successfully created.", options


@app.callback(
    Output('binning-slider-output', 'children'),
    [Input('binning-slider', 'value')])
def update_output(value):
    return f'You have selected a binning of {value} kb'


@app.callback(
    Output('index-binning-button', 'n_clicks'),
    Output('index-binning-output', 'children'),
    Input('index-binning-button', 'n_clicks'),
    [State('filament-index-dropdown', 'value'),
     State('binning-slider', 'value'),
     State('cpu-dropdown', 'value')]
)
def kmers_index_binning(n_clicks, filaments_index, binning, cpu):
    pass

    # if n_clicks == 0 or n_clicks is None:
    #     return 0, ""
    # if len(filaments_index) == 0:
    #     return 0, "Please select at least one ssDNA-Rad51 filament kmer index."
    #
    # for index in filaments_index:
    #     with open(index, "rb") as pickle_file:
    #         kmers_index = pickle.load(pickle_file)
    #         kmers_binned_index = copy.deepcopy(kmers_index)
    #         kmers_binned_table = np.zeros((len(rad51_kmers_array), len(chr_bins_list)), dtype=np.int32)
    #         with (Pool(cpu) as p):
    #             results = p.map(idx.process_binning,  [(ii_kmer, kmer, rad51_kmers_index, chr_bins_list, b)
    #                  for ii_kmer, kmer in enumerate(rad51_kmers_array)])
    #
    #     fil_name = os.path.basename(index).split("_")[0]
    #     gnm = os.path.basename(index).split("_")[1]
    #     k = int(os.path.basename(index).split("_")[2].split(".")[0][1:])
    #
    #     fil_kmers_index_binned = idx.binning_kmers_index(fil_kmers_index, binning)
    #     unbinned_pickle_path = join(INDEX_DIRECTORY, f"{fil_name}_k{k}_{binning}kb.pkl")
    #     if not exists(pickle_path):
    #         with open(pickle_path, "wb") as pickle_file:
    #             pickle.dump(fil_kmers_index_binned, pickle_file, protocol=pickle.HIGHEST_PROTOCOL)




if __name__ == '__main__':
    app.run_server(debug=True)
