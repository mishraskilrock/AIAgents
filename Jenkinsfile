pipeline {
    agent any

    parameters {
        string(name: 'QA_API_URL', defaultValue: '', description: 'Configured QA Agent API base URL')
        string(name: 'QA_PROJECT_ID', defaultValue: 'ai-qa-agent', description: 'Project registry ID')
        string(name: 'QA_ENVIRONMENT_ID', defaultValue: 'local', description: 'Project environment ID')
        string(name: 'TEST_REQUEST_FILE', defaultValue: 'tests/data/execution_requests.json', description: 'Workspace JSON/YAML request file')
        string(name: 'API_KEY_CREDENTIAL_ID', defaultValue: '', description: 'Jenkins Secret Text credential ID for the API key')
    }

    options {
        timestamps()
        timeout(time: 20, unit: 'MINUTES')
    }

    stages {
        stage('Trigger and collect QA run') {
            steps {
                script {
                    if (!params.QA_API_URL?.trim()) {
                        error('QA_API_URL must be supplied as a Jenkins parameter.')
                    }
                    if (!params.API_KEY_CREDENTIAL_ID?.trim()) {
                        error('Configure API_KEY_CREDENTIAL_ID with a Jenkins Secret Text credential.')
                    }
                }
                withCredentials([
                    string(
                        credentialsId: params.API_KEY_CREDENTIAL_ID,
                        variable: 'AI_QA_AGENT_API_KEY'
                    )
                ]) {
                    powershell '''
                        $ErrorActionPreference = 'Stop'
                        python scripts\\jenkins_trigger.py `
                          --api-url "$env:QA_API_URL" `
                          --project-id "$env:QA_PROJECT_ID" `
                          --environment-id "$env:QA_ENVIRONMENT_ID" `
                          --test-request-file "$env:TEST_REQUEST_FILE"
                    '''
                }
            }
        }
    }

    post {
        always {
            junit testResults: 'reports/jenkins/**/report.xml', allowEmptyResults: true
            archiveArtifacts artifacts: 'reports/jenkins/**/*', allowEmptyArchive: true
        }
        success {
            echo 'The QA Agent sent any configured execution notifications.'
        }
    }
}
