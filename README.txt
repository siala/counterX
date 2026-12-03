counterX
========

Python environment setup
------------------------

Prerequisite: Install Anaconda or Miniconda so that the conda command is
available in your terminal. Run the following commands in Bash or Zsh.

1. Create a new Python environment named counterx:

   conda create --name counterx python=3.11 pip

   Confirm the installation when prompted.

2. Activate the environment BEFORE installing the packages:

   source activate counterx

   Repeat this activation step whenever you open a new terminal to work
   on the project.

3. Install scikit-learn, pandas, and docplex inside the active environment:

   python -m pip install scikit-learn pandas docplex

4. Verify that the packages can be imported:

   python -c "import sklearn, pandas, docplex; print('Packages imported successfully.')"
