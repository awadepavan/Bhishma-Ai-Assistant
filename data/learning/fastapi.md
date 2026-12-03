# FastAPI Learning

## Purpose

Pavan is learning FastAPI primarily for Python backend development and
AI application development.

FastAPI can be used as the backend layer for Bhishma.

## Important Concepts

Topics to learn and practice:

- FastAPI application structure
- Routes
- Path parameters
- Query parameters
- Request bodies
- HTTP methods
- GET
- POST
- PUT
- PATCH
- DELETE
- Status codes
- Error handling
- Dependency injection
- Middleware
- Authentication
- Async endpoints

## Pydantic

Pydantic is important when working with FastAPI.

It is used for:

- Data validation
- Request validation
- Response models
- Python type checking
- Structured data models

Example concept:

Client Request
↓
Pydantic Model
↓
Validation
↓
FastAPI Route
↓
Business Logic
↓
Response

## Bhishma Use Case

FastAPI can expose endpoints such as:

POST /chat

GET /conversations

GET /conversations/{id}

POST /memory

GET /profile

POST /documents

These endpoints can connect the frontend with Bhishma's AI system.

## Learning Goal

FastAPI should be learned by building real components of Bhishma rather than
only studying isolated examples.

Preferred approach:

Learn Concept
↓
Build Endpoint
↓
Test Endpoint
↓
Connect Database
↓
Connect AI
↓
Use From Frontend
