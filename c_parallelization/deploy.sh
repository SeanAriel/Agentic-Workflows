#!/usr/bin/env bash

set -euo pipefail

# Usage: ./deploy.sh <action> [optional-args]
# Actions:
#   enable-services
#   create-service-accounts
#   grant-permissions
#   deploy-vector-search-worker
#   deploy-synthesis-worker
#   deploy-workflow
#   run-workflow [query]
#   test-vector-search
#   test-synthesis
#   test-workers
#
# Environment overrides (optional):
#   REGION (default: us-central1)
#   RUNTIME (default: python312)
#   WORKFLOW_NAME (default: parallel-rag-workflow)

REGION=${REGION:-us-central1}
RUNTIME=${RUNTIME:-python312}
WORKFLOW_NAME=${WORKFLOW_NAME:-parallel-rag-workflow}
# Memory/timeout settings (override via env). Gen2 CF on Cloud Run defaults can be low for LLM libs
VECTOR_MEMORY=${VECTOR_MEMORY:-512Mi}
SYNTH_MEMORY=${SYNTH_MEMORY:-1Gi}
TIMEOUT=${TIMEOUT:-300}
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
VECTOR_SEARCH_SRC="${SCRIPT_DIR}/vector_search"
SYNTHESIZE_SRC="${SCRIPT_DIR}/synthetize"

log() { echo "[deploy] $*"; }
err() { echo "[deploy][error] $*" >&2; }

require_action() {
    if [ $# -lt 1 ]; then
        err "Missing action. See header for usage.";
        exit 1;
    fi
}

get_context() {
    PROJECT_ID=$(gcloud config get-value project)
    FN_SA_EMAIL="fn-worker-sa@${PROJECT_ID}.iam.gserviceaccount.com"
    WF_SA_EMAIL="workflow-sa@${PROJECT_ID}.iam.gserviceaccount.com"
}

get_run_url() {
    local service_name="$1"
    gcloud run services describe "$service_name" \
        --region "${REGION}" \
        --format='value(status.url)'
}

get_token() {
    gcloud auth print-identity-token
}

enable_services() {
    log "Enabling required services in project $(gcloud config get-value project)"
    gcloud services enable \
        cloudfunctions.googleapis.com \
        workflows.googleapis.com \
        aiplatform.googleapis.com \
        run.googleapis.com \
        cloudbuild.googleapis.com \
        apigateway.googleapis.com
}

create_service_accounts() {
    log "Creating service accounts"
    gcloud iam service-accounts create fn-worker-sa \
        --display-name="Service Account for Agent Workers" || true

    gcloud iam service-accounts create workflow-sa \
        --display-name="Service Account for Main Agent Workflow" || true
}

grant_permissions() {
    get_context
    log "Granting permissions to service accounts in project ${PROJECT_ID}"
    gcloud projects add-iam-policy-binding "$PROJECT_ID" \
        --member="serviceAccount:${WF_SA_EMAIL}" \
        --role="roles/run.invoker"

    gcloud projects add-iam-policy-binding "$PROJECT_ID" \
        --member="serviceAccount:${FN_SA_EMAIL}" \
        --role="roles/aiplatform.user"
}

deploy_vector_search_worker() {
    get_context
    log "Deploying Cloud Function: vector-search-worker (${REGION}, ${RUNTIME})"
    gcloud functions deploy vector-search-worker \
        --gen2 \
        --region="${REGION}" \
        --runtime="${RUNTIME}" \
        --source="${VECTOR_SEARCH_SRC}" \
        --entry-point=get_vector_context \
        --trigger-http \
        --no-allow-unauthenticated \
        --service-account="${FN_SA_EMAIL}" \
        --memory="${VECTOR_MEMORY}" \
        --timeout="${TIMEOUT}"
}

deploy_synthesis_worker() {
    get_context
    log "Deploying Cloud Function: synthesis-worker (${REGION}, ${RUNTIME})"
    gcloud functions deploy synthesis-worker \
        --gen2 \
        --region="${REGION}" \
        --runtime="${RUNTIME}" \
        --source="${SYNTHESIZE_SRC}" \
        --entry-point=synthesize_answer \
        --trigger-http \
        --no-allow-unauthenticated \
        --service-account="${FN_SA_EMAIL}" \
        --memory="${SYNTH_MEMORY}" \
        --timeout="${TIMEOUT}"
}

deploy_workflow() {
    get_context
    log "Deploying Workflow: ${WORKFLOW_NAME} (location=${REGION})"
    gcloud workflows deploy "${WORKFLOW_NAME}" \
        --source=parallel_workflow.yaml \
        --location="${REGION}" \
        --service-account="${WF_SA_EMAIL}"
}

run_workflow() {
    local query_input=${1:-"What is the employee bonus policy?"}
    log "Running Workflow: ${WORKFLOW_NAME} (location=${REGION}) with query='${query_input}'"
    gcloud workflows run "${WORKFLOW_NAME}" \
        --location="${REGION}" \
        --data="{\"query\": \"${query_input}\"}"
}

test_vector_search() {
    log "Testing vector-search-worker"
    local url token
    url=$(get_run_url vector-search-worker)
    if [ -z "$url" ]; then err "Could not resolve vector-search-worker URL"; exit 1; fi
    token=$(get_token)
    curl -i \
        -H "Authorization: Bearer ${token}" \
        -H "Content-Type: application/json" \
        -d '{"query":"test"}' \
        "$url"
}

test_synthesis() {
    log "Testing synthesis-worker"
    local url token
    url=$(get_run_url synthesis-worker)
    if [ -z "$url" ]; then err "Could not resolve synthesis-worker URL"; exit 1; fi
    token=$(get_token)
    curl -i \
        -H "Authorization: Bearer ${token}" \
        -H "Content-Type: application/json" \
        -d '{"query":"What is the employee bonus policy?","vector_context":"X","web_context":"Y"}' \
        "$url"
}

test_workers() {
    test_vector_search
    echo
    test_synthesis
}

require_action "$@"
ACTION=$1; shift || true

case "$ACTION" in
  enable-services)
    enable_services
    ;;
  create-service-accounts)
    create_service_accounts
    ;;
  grant-permissions)
    grant_permissions
    ;;
  deploy-vector-search-worker)
    deploy_vector_search_worker
    ;;
  deploy-synthesis-worker)
    deploy_synthesis_worker
    ;;
  deploy-workflow)
    deploy_workflow
    ;;
  run-workflow)
    run_workflow "${1:-}"
    ;;
  test-vector-search)
    test_vector_search
    ;;
  test-synthesis)
    test_synthesis
    ;;
  test-workers)
    test_workers
    ;;
  *)
    err "Unknown action: $ACTION"; exit 1;
    ;;
esac