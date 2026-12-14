pipeline {
  agent { label 'prod' }
  options { timestamps(); disableConcurrentBuilds(); skipDefaultCheckout(true) }
  parameters {
    choice(name: 'TASK', choices: ['lint', 'docker-build', 'pr-tests', 'merge-tests', 'deploy'], description: 'GitHub Actions workflow to run')
  }
  stages {
    stage('Checkout') { steps { checkout scm } }
    stage('Lint') {
      when { expression { params.TASK == 'lint' } }
      steps {
        sh '''
          python3.7 -m pip install --upgrade pip pre-commit interrogate
          pre-commit install
          pre-commit run --all-files
          interrogate -v --ignore-init-method --ignore-module --ignore-nested-functions --ignore-regex "__repr__" --fail-under 80 mmpose
        '''
      }
    }
    stage('Docker build') {
      when { expression { params.TASK == 'docker-build' } }
      steps { sh 'docker buildx build --load -f docker/Dockerfile --build-arg PYTORCH=2.3.1 --build-arg CUDA=11.8 --build-arg CUDNN=8 -t mmpose:latest .' }
    }
    stage('Linux tests') {
      when { expression { params.TASK in ['pr-tests', 'merge-tests'] } }
      steps {
        sh '''
          set -eu
          python3 -m pip install --upgrade pip setuptools wheel numpy
          python3 -m pip install git+https://github.com/open-mmlab/mmengine.git@main
          python3 -m pip install -U openmim
          mim install 'mmcv >= 2.0.0'
          python3 -m pip install git+https://github.com/open-mmlab/mmdetection.git@dev-3.x
          python3 -m pip install -r requirements/tests.txt -r requirements/runtime.txt -r requirements/albu.txt -r requirements/poseval.txt
          rm -rf .eggs
          python3 -m pip install -e .
          coverage run --branch --source mmpose -m pytest tests/
          coverage xml
          coverage report -m
        '''
      }
    }
    stage('Publish to PyPI') {
      when { expression { params.TASK == 'deploy' && env.TAG_NAME } }
      steps {
        sh 'python3.7 -m pip install wheel twine && python3.7 setup.py sdist bdist_wheel'
        withCredentials([string(credentialsId: 'pypi_password', variable: 'PYPI_TOKEN')]) {
          sh 'python3.7 -m twine upload dist/* -u __token__ -p "$PYPI_TOKEN"'
        }
      }
    }
  }
  post { always { cleanWs() } }
}
// Windows test matrix entries from GitHub Actions need a Windows Jenkins agent and are omitted here.
