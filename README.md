# pythonProjectTemplate

## Description

This repository includes a template for a python project with automated project setup capabilities.

## Getting started

### Prerequisites

To make use of the automated project setup you need to install Python, Make and Poetry on your machine.

#### Install Make

[Make](https://www.gnu.org/software/make/) is a tool developed by the GNU project to control system executables based on programs written into
a `Makefile` in the project's root directory.
In this project template it enables the automation of virtual environment- and git-initialization.

On Windows machines the [Make software package](https://community.chocolatey.org/packages/make) can be easily installed with the [Chocolatey](https://chocolatey.org/install)
software package manager.

#### Install Poetry

[Poetry](https://python-poetry.org/) is a Python dependency and package management tool. In this project template it is used to declare
Python libraries in the `pyproject.toml`, to define tool configurations, to resolve package dependencies
and to install a virtual environment.

To install poetry on your machine follow the instruction in the [Poetry documentation](https://python-poetry.org/docs/).

### Initial project setup

To set up your project first clone this project template to your local repository.
Then run the `project_setup` target that is defined in the `Makefile` by executing `make project_setup` in your CLI.

This command will automatically execute the following steps:
1) Delete the project template `/.git` directory and the `poetry.lock` file.
2) Initialize a `/.git` directory in your local repository.
3) Create and install a virtual environment defined in the `pyproject.toml` using Poetry.
4) Install and update `pre-commit` hooks.

#### Project setup for template developers
If you are working on the project template itself, run the `dev_project_setup` target that is defined in the `Makefile`
by executing `make dev_project_setup` in your CLI as this will leave the original project template `/.git` directory
untouched.

## Project template structure

The structure of this project template is based on the [Cookiecutter Data Science template](https://drivendata.github.io/cookiecutter-data-science/#cookiecutter-data-science).

```
 ├─ configs                              <- set of .yaml configuration files used by the python package hydra
 │   │                                      for configuration management
 │   └──  main.yaml                       <- main configuration file used in this project template
 │
 ├─ data                                 <- data storage collects data from data processing steps
 │
 ├─ docs                                 <- HTML file based documentation automatically created and
 │                                          updated by a pre-commit hook using the pdock3 python package
 ├─ logs                                 <- logging files automatically created by python package hydra
 │
 ├─ models                               <- trained and serialized models
 │
 ├─ notebooks                            <- jupyter notebooks for early code development and experimentation
 │
 ├─ references                           <- additional explanatory data
 │
 ├─ reporting                            <- descriptive result documentation and visualization
 │                                          created along data processing
 │
 ├─ src                                  <- python module with main source code
 │   │
 │   ├── utils                           <- utility class and function storage
 │   │
 │   ├── dummy.py                        <- dummy script with example hydra configuration
 │   └── __init__.py                     <- __init__.py file
 │
 ├─ .gitignore                           <- .gitignore file
 │
 ├─ .pre-commit-config.yaml              <- definition of pre-commit hooks to be installed
 │
 ├─ Makefile                             <- set of make targets for automation of system executables such as
 │                                           `make project_setup`
 │
 ├─ pyproject.toml                       <- pyproject.toml file for Poetry configuration
 │
 └── README.md                           <- top-level README for developers working with this project template
```

## Project template features

This project template includes functional features that allow for some automation of software development processes.

### Pre-commit hooks

[Pre-commit](https://pre-commit.com/) is a Python package that installs git hook scripts that are listed in the `pyproject.toml` file and
configurated in the `.pre-commit-config.yaml` file. Git hooks get triggered at every commit and are used in this
project template to enforce best practices in code formatting, perform simple checks on code quality and automate
various code formatting tasks.

The provided pre-commit hooks include the following Python packages:
* [Black](https://black.readthedocs.io/en/stable/): Checks Python code format and automatically reformats code to conform with the Black code style.
* [Black-jupyter](https://black.readthedocs.io/en/stable/): Variant of Black designed for formatting of Jupyter notebooks.
* [Ruff](https://beta.ruff.rs/docs/): Checks Python code for coding standards and style guides by a rule set that includes functionalities
of the following Python packages:
  * [flake8](https://flake8.pycqa.org/en/latest/): Checks Python code for syntax errors, style violations and potential code quality issues.
  * [isort](https://pycqa.github.io/isort/): Sorts imports.
  * [pydocstyle](http://www.pydocstyle.org/en/stable/): Checks docstrings for Google's docstring convention.
* [Pycln](https://hadialqattan.github.io/pycln/#/): Removes unused and unnecessary imports from Python code.
* [trailing-whitespace](https://pre-commit.com/hooks.html): Identifies and removes trailing whitespace at the end of code lines.
* [end-of-file-fixer](https://pre-commit.com/hooks.html): Ensures each file ends with a new line.
* [mypy](https://mypy-lang.org/): Checks Python code for type related errors.
* [interrogate](https://interrogate.readthedocs.io/en/latest/#): Checks Python code for docstring documentation.

### Automated HTML documentation with pdoc

This project template uses the Python package [pdoc](https://pdoc3.github.io/pdoc/) to automatically generate an HTML based documentation from
the code base's docstrings.

The documentation process is written as the `docs` target into the `Makefile`and can be manually executed by typing
`make docs` in your CLI. The resulting HTML files are saved to the `/docs` directory of the project template's
structure.

To view the created project documentation, open the `index.html` from the `/docs/src` directory in your browser.

## Configuration management with Hydra

This project template uses the open-source configuration management tool [Hydra](https://hydra.cc/). It offers structured and
hierarchical parameter setting in `.yaml` files, parameter pre-setting of configuration groups in the directory
structure and logging capabilities. Parameter- and multirun settings can be directly overwritten and defined from the CLI.

Configurations are set in the `main.yaml` file in the `/configs` directory.

Logging is automated and configurations are saved on each run to the `/logs` directory.
