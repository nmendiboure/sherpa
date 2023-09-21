import dash
import os
import base64
import pickle
import numpy as np
from os.path import join, dirname, exists
from itertools import product
from multiprocessing import Pool, cpu_count
import dash_bootstrap_components as dbc
from dash import html, dcc
from dash.dependencies import Input, Output, State

from utils.regex import find_kmers_index
from classes.genome import Genome


app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP, 'assets/style.css'])
app.config.suppress_callback_exceptions = True

DATA_DIRECTORY = join(dirname(dirname(os.getcwd())), "data")
INPUTS_DIRECTORY = join(DATA_DIRECTORY, "inputs")
INDEX_DIRECTORY = join(INPUTS_DIRECTORY, "index")
TEMPORARY_DIRECTORY = join(DATA_DIRECTORY, "__cache__")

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


def generate_kmers(kmer_size: int, alphabet: str = "acgt"):
    kmers_list = product(alphabet, repeat=kmer_size)
    return [''.join(kmer) for kmer in kmers_list]


def process_kmer(args):
    ii_k, kmer, genome = args
    print(f"kmer #{ii_k} : {kmer}")

    genome_count = 0
    for chr_name, chr_sequence in genome.chr_sequences.items():
        watson_positions = find_kmers_index(chr_sequence[0], kmer)
        crick_positions = find_kmers_index(chr_sequence[1], kmer)
        genome_count += len(watson_positions) + len(crick_positions)

    counter = 0
    kmer_occurrences = np.zeros((genome_count, 3), dtype=np.int32)
    for chr_name, chr_sequence in genome.chr_sequences.items():
        chr_id = int(chr_name[3:])
        watson_positions = find_kmers_index(chr_sequence[0], kmer)
        crick_positions = find_kmers_index(chr_sequence[1], kmer)
        for w_pos in watson_positions:
            kmer_occurrences[counter] = [chr_id, 1, w_pos]
            counter += 1
        for c_pos in crick_positions:
            w_pos = len(chr_sequence[0]) - c_pos
            kmer_occurrences[counter] = [chr_id, -1, w_pos]
            counter += 1

    return kmer, kmer_occurrences


app.layout = dbc.Container([
    dbc.Row(
        dbc.Col(
            html.H1('CoSMoHS : Computational Stochastic Modelling for Homology Search'),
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
        ], width=8, style={'margin-top': '0px', 'margin-bottom': '25px'}),

        dbc.Col([
            html.Button(
                id="clear-list",
                className="btn btn-danger",
                children="Clear List",
            )
        ], style={'margin-top': '35px', 'margin-bottom': '0px', 'margin-left': '40px'}),
    ]),

    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader(
                    dbc.Row([
                        dbc.Col([
                            html.Label('Kmer index (genome wide)', style={'font-size': '16px'}),
                        ], width=3),

                        dbc.Col([
                            html.Button(
                                id="kmer-indexing-button",
                                children="Submit",
                                style={
                                    "background-color": "#2f99c0",
                                    "color": "#fff",
                                    "border": "none",
                                    "padding": "5px 5px",
                                    "font-size": "16px",
                                    "border-radius": "3px",
                                    "cursor": "pointer",
                                    "width": "100%",
                                }
                            )
                        ], width={'size': 1, 'offset': 8}),
                    ])
                ),

                dbc.CardBody([
                    dbc.Row([
                        dbc.Col([
                            html.Label("Select a kmer size :", style={'margin-bottom': '10px'}),
                            dcc.Slider(
                                id='kmer-size-slider',
                                min=3,
                                max=15,
                                step=1,
                                value=8,
                                marks={i: str(i) for i in [3, 8, 15]},
                                included=False,
                            ),
                        ], width=4),

                        dbc.Col([
                            html.Label("Select a genome fasta file :", style={'margin-bottom': '10px'}),
                            dcc.Dropdown(
                                id='genome-dropdown',
                                options=[],
                                value=[],
                                placeholder="Select genome fasta",
                                multi=False
                            )
                        ], width=3, style={'margin-left': '20px'}),

                        dbc.Col([
                            html.Label("Specify CPU numbers :", style={'margin-bottom': '10px'}),
                            dcc.Dropdown(
                                id='cpu-dropdown',
                                options=list(map(lambda x: {'label': x, 'value': x}, range(1, cpu_count() + 1))),
                                value=1,
                                placeholder="cpu count",
                                multi=False
                            )
                        ], width=3, style={'margin-left': '20px'}),
                    ]),

                    dbc.Row([
                        dbc.Col([
                            html.Div(id='kmer-size-slider-output', style={'font-size': '14px'}),
                        ], style={'margin-top': '20px'}),
                    ]),

                    dbc.Row([
                        dbc.Col([
                            html.Div(id='kmer-index-output', style={'font-size': '14px'}),
                        ], style={'margin-top': '20px'}),
                    ]),
                ]),
            ]),
        ]),
    ]),
])


@app.callback(
    Output('kmer-size-slider-output', 'children'),
    [Input('kmer-size-slider', 'value')])
def update_output(value):
    return f'There is a total of {4**value} possible kmers.'


@app.callback(
    Output("genome-dropdown", "options"),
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
        return files, n_clicks
    else:
        options = []
        for filename in files:
            options.append({'label': filename, 'value': os.path.join(TEMPORARY_DIRECTORY, filename)})
        return options, n_clicks


@app.callback(
    Output('kmer-index-output', 'children'),
    Input('kmer-indexing-button', 'n_clicks'),
    [State('genome-dropdown', 'value'),
     State('kmer-size-slider', 'value'),
     State('cpu-dropdown', 'value')]
)
def index_kmer_genome(n_clicks, genome_file, k, cpu):

    if n_clicks == 0 or n_clicks is None:
        return ""
    if genome_file is None:
        return "Please select a valid genome fasta file."

    gnm_name = os.path.basename(genome_file).split(".")[0]
    kmers_index_name = f"{gnm_name}_k{k}.pkl"
    kmers_index_path = join(INDEX_DIRECTORY, kmers_index_name)
    if exists(kmers_index_path):
        return f"kmers index '{kmers_index_name}' already exists. Click again to overwrite."

    genome = Genome(gnm_name)
    genome.read_file(genome_file)

    if not exists(INDEX_DIRECTORY):
        os.makedirs(INDEX_DIRECTORY)

    kmers = generate_kmers(k)
    with Pool(cpu) as p:
        results = p.map(process_kmer, [(ii_kmer, kmer, genome) for ii_kmer, kmer in enumerate(kmers)])

    kmers_table = {kmer: kmer_occ for kmer, kmer_occ in results}
    sorted_kmers_table = dict(sorted(kmers_table.items(), key=lambda x: x[0].lower()))
    with open(kmers_index_path, "wb") as pickle_file:
        pickle.dump(sorted_kmers_table, pickle_file, protocol=pickle.HIGHEST_PROTOCOL)

    return f"Kmers index {kmers_index_name} successfully created."


if __name__ == '__main__':
    app.run_server(debug=True)
