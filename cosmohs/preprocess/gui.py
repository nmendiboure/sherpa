import os
import pandas as pd
import numpy as np
import classes.donor as donor
import classes.genome as genome
import classes.filament as filament

import dash
from dash import html
from dash import dcc
from ast import literal_eval
from dash.dependencies import Input, Output, State
import plotly.graph_objects as go

app = dash.Dash(__name__,
                external_stylesheets=["https://maxcdn.bootstrapcdn.com/bootstrap/4.5.2/css/bootstrap.min.css"])

app.layout = html.Div([
    html.Div([
        html.Label("Upload fasta file (e.g. S288c_genome.fa):", style={'margin': '10px'}),
        dcc.Upload(
            id='fasta-file-upload',
            children=html.Div([
                ' Drag and drop or ', html.A('select a file')
            ]),
            style={
                'width': '100%',
                'height': '60px',
                'lineHeight': '60px',
                'borderWidth': '1px',
                'borderStyle': 'dashed',
                'borderRadius': '5px',
                'textAlign': 'center',
                'margin': '10px'
            },
            multiple=False
        ),
        html.Div(id='fasta-file-name', style={'margin': '10px'}),
        html.Button("Create genome pickle", id="create-genome-button", className="btn btn-primary", style={'margin': '10px'}),
        html.Div(id='click-buttom-genome', style={'margin': '10px'}),
        html.Label("Output directory for the genome pickle : ", style={'margin': '10px'}),
        dcc.Input(id='output-dir-genome', type='text', placeholder=os.getcwd(),
                  style={'margin': '10px', 'width': '600px'}),
        html.Div(id='genome-output-dir', style={'margin': '10px'}),
        html.Label("Upload sequences table (e.g. sequences.tsv):", style={'margin': '10px'}),
        dcc.Upload(
            id='sequences-file-upload',
            children=html.Div([
                ' Drag and drop or ', html.A('select a file')
            ]),
            style={
                'width': '100%',
                'height': '60px',
                'lineHeight': '60px',
                'borderWidth': '1px',
                'borderStyle': 'dashed',
                'borderRadius': '5px',
                'textAlign': 'center',
                'margin': '10px'
            },
            multiple=False
        ),
        html.Div(id='sequences-file-name', style={'margin': '10px'}),
        html.Label("Output directory for the filament pickle : ", style={'margin': '10px'}),
        dcc.Input(id='output-dir', type='text', placeholder=os.getcwd(),
                  style={'margin': '10px', 'width': '600px'}),
    ]),
    html.Div([
        html.H4("Create Donor", style={'margin': '10px'}),
        html.Div([
            html.Label("Name: ", style={'margin': '10px'}),
            dcc.Input(id='donor-name', type='text', placeholder='lys2',
                      style={'margin': '10px', 'width': '150px'}),
        ],),
        html.Div([
            html.Label("Chromosome: ", style={'margin': '10px'}),
            dcc.Input(id='donor-chromosome', type='text', placeholder='chr2',
                      style={'margin': '10px', 'width': '150px'}),
        ],),
        html.Div([
            html.Label("Strand: ", style={'margin': '10px'}),
            dcc.Input(id='donor-strand', type='text', placeholder='negative',
                      style={'margin': '10px', 'width': '150px'}),
        ],),
        html.Div([
            html.Label("Positions: ", style={'margin': '10px'}),
            dcc.Input(id='donor-positions', type='text', placeholder='339258, 343437',
                      style={'margin': '10px', 'width': '250px'}),
        ],),
        html.Div([
            html.Label("Bins: ", style={'margin': '10px'}),
            dcc.Input(id='donor-bins', type='text', placeholder='chr2_320000_340000, chr2_340000_360000',
                      style={'margin': '10px', 'width': '350px'}),
        ]),
        html.Button("Create Donor", id="create-donor-button", className="btn btn-primary", style={'margin': '10px'}),
        html.Div(id='donor-created', style={'margin': '10px'})
    ]),
    html.Button("Create filament pickle", id="create-filament-button",
                className="btn btn-primary", style={'margin': '10px'}),
    html.Div(id="plots", style={'margin': '10px'})
])


@app.callback(
    Output('fasta-file-name', 'children'),
    [Input('fasta-file-upload', 'filename')]
)
def update_fasta_file_name(filename):
    if filename is None:
        return "No file selected"
    return f"Selected file : {filename}"


@app.callback(
    Output('sequences-file-name', 'children'),
    [Input('sequences-file-upload', 'filename')]
)
def update_sequences_file_name(filename):
    if filename is None:
        return "No file selected"
    return f"Selected file : {filename}"


@app.callback(
    Output("plots", "children"),
    [Input("create-genome-button", "n_clicks")],
    [State("fasta-file-upload", "contents"),
     State("fasta-file-upload", "filename"),
     State("sequences-file-upload", "contents"),
     State("sequences-file-upload", "filename"),
     State("output-dir", "value")]
)
def execute_script(n_clicks, fasta_contents, fasta_filename, sequences_contents, sequences_filename, output_dir):
    if n_clicks is None or fasta_contents is None or sequences_contents is None:
        return None



@app.callback(
    Output('donor-created', 'children'),
    [Input('create-donor-button', 'n_clicks')],
    [State('donor-name', 'value'),
     State('donor-chromosome', 'value'),
     State('donor-strand', 'value'),
     State('donor-positions', 'value'),
     State('donor-bins', 'value')]
)
def create_donor(n_clicks, name, chromosome, strand, positions, bins):
    if n_clicks is None:
        return None

    positions_list = [int(p.strip()) for p in positions.split(',')]
    bins_list = [b.strip() for b in bins.split(',')]

    new_donor = donor.Donor(
        name=name,
        chromosome=chromosome,
        strand=strand,
        positions=positions_list,
        bins=bins_list
    )

    return f"Donor '{name}' created with {len(positions_list)} positions and {len(bins_list)} bins"



if __name__ == "__main__":
    app.run_server(debug=True)

