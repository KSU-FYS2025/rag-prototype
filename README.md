# Rag Prototype for First Year Scholar 2025

This program provides the backend for the Bringing AR Beyond the Lab research project conducted under KSU assistant
professor Brooke Zhao.

## Key Features

* RAG search through a vector database through pymilvus
* AI reasoning through said vector database through ollama
* Websocket communication with the Unity project through fastAPI

## Building and Running

### Supported Platforms & Hardware Requirements

The basic hardware requirement for this project is the ability to run virtualization through WSL.

If running through the university provided virtual machine (this is for you Jalal) log in to the virtual machine and run

```bash
PYTHONPATH=<Project Root Directory> uv run adk web app/AI --host <IP of the VM> --port 8080
```

to access the adk test suite. This is really only used for running the adk eval sets. The current used one is called
excel_queries

That only covers the text agent (`full_agent`). To run the same queries on the live agent (`audio_relay`), run this from
the project root instead of using adk web or `adk eval`, whose live mode doesn't work with this agent:

```bash
uv run python -m app.AI.audio_relay.evals.run_eval
```

Add `--only "Room 2224"` to only run the queries containing that text. Results are saved to
`app/AI/audio_relay/.adk/eval_history`.

It also prints the time and tokens the agent took per query category (from `results/ExcelQueries.json`), and saves them
for each query to a `.timings.csv` in the same folder. "Tool" tokens are the ones used by the text agents that the live
agent's tools run. Add `--parallelism 1` when the times matter, since it otherwise runs four
conversations at once, which can slow each other down.

You can also run

```bash
CUDA_VISIBLE_DEVICES=2 uv run fastapi dev --host <IP of the VM> --port 8000
```

To start the fastapi server of which the backend runs on. Navigating to route `http://<IP of the VM>/audio/test` brings
you to the backend mockup that I made. This includes a log of everything that's sent to/ from the websocket.

If running on macOS, you can just skip to Setting up UV. Unfortunately, the project does not support
linux, so it cannot run on that platform. If on windows, follow the instructions in the following section:

### Environment file

Before running the backend, first create a .env file in the root of the project, and add the following
variables to it.

```dotenv
AI_MODEL=deepseek-r1:8b
POI_JSON_PATH=<UNITY_SCENE_NAME>.json
DB_URL=database.db
```

Note: substitute the `<UNITY_SCENE_NAME>` for the latest scene according to the Unity project's repository.

You may put whatever AI model you'd like for the `AI_MODEL` field, however please ensure you have this installed
within ollama

### POI JSON Information

Before continuing, make sure you export the POIs as json. To do this, use the instructions in the repository for the
Unity project to go to the most up-to-date scene, then open the project, click on POITools and click export. In the file
picker, navigate to the root of the backend project, then click save.

### Running on Docker:

NOTE: These instructions are super outdated. Take everything here with a grain of salt

In order to setup the docker, ensure you have downloaded and
installed [Docker Desktop](https://www.docker.com/products/docker-desktop/)
and followed their setup directions. Once setup, go to the project in pycharm (you may need to clone
the repository if not already done), and open the terminal. In the terminal, run the following:

```bash
docker compose up
```

When you run this command, it will run automatically and setup the entire backend. There have been
issues with this so be warned.

Congrats, you are now able to run the project! If you wish to edit the project in Pycharm, please
follow the instructions below.

### Setting up UV

There are two different methods for installing and running pip. If you are using pycharm, I recommend
installing it through pycharm. Otherwise, follow the command line instructions.

#### Through Pycharm

Once you've loaded the project, go to the settings cog in the top right and press settings, or alternatively, press
`CTRL+ALT+S` to enter the settings menu. Once in the settings menu, double-click on python, then click on
interpreter in the sidebar. Click Add interpreter, then add local interpreter. Then click the dropdown next to type,
then press UV. If you get a prompt that UV is not installed, click install via pip. Once it is done installing click ok,
then you should be able to continue with the instructions below.

#### Through the Command Line

UV is a pip alternative that supports, and automatically updates, pyproject.toml files.
It's also much faster, so it's primarily used to keep build times low. I'm tailoring this guide
towards pycharm because it's the IDE that I use, but it shouldn't be difficult to adapt it
to other IDEs.

If you are in windows, open the terminal in pycharm or just powershell, and run the following commands:

```bash
py -m pip install --user pipx
pipx install uv
```

If you get an error that looks like

```
WARNING: The script pipx.exe is installed in <SOME PATH> which is not on PATH
```

Run the command:

```
<PATH>\pipx.exe ensurepath
```

replacing \<PATH\> with the path the warning gave you. This makes sure that you are able to run it without having
to type out the entire install path the whole time.

### Through `winget`

You may also be able to run,

```bash
winget install --id=astral-sh.uv -e
```

to skip the pipx install, however I haven't tested this, so I'm not certain if it would work.

### Post-uv installation

Once uv is installed, you may need to restart your terminal or pycharm (or both!) before being able to run it.
Once you have, run `uv sync` within the project to make sure that you have the correct packages installed.
Then, you're done! You can then run the project by running the command `uv run fastapi run`.

## Setup

### Running the Backend and Unity Scene on the same computer

If you are running both on the same computer, there are no additional setup steps. Simply ensure that the docker image
is running before you use it.

### Running the Backend and Unity Scene on different computers

Once you have the system running, you have to get the IP address of your computer on your local network. This can be
done through a variety of means and varies from OS to OS. You can replace the `localhost` portion in the RealTimeQuery
object with your computer's local IP