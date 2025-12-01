# Accelerate generative AI RAG use cases using Amazon Bedrock and Oracle AI Database 26ai vector capabilities in Oracle Database@AWS

1. [Overview](#Overview)
    - [Architecture](#architecture)
2. [Prerequisites](#prerequisites)
3. [Deployment Steps](#deployment-steps)
6. [Cleanup](#cleanup)
9. [Authors](#authors)

## Overview
Generative AI – a category of artificial intelligence algorithms that can generate new content based on existing data — has been hailed as the next frontier for various industries, from tech to financial services, e-commerce and healthcare. The driving force behind the capabilities of generative AI chatbots lies in their foundation models. These models consist of expansive neural networks meticulously trained on vast amounts of unstructured, unlabeled data spanning various formats, including text and audio. The versatility of foundation models enables their utilization across a wide range of tasks, showcasing their limitless potential. In this Guidance, we will build an AI chatbot using Oracle AI Database 26ai as the vector store deployed in ODB@AWS. You can create an enterprise ready RAG application using a combination of different services including Amazon Bedrock, Oracle AI Database 26ai as vector database, and open-source frameworks such as LangChain for interacting with all the components.

In this guidance, we provide a step-by-step guide with all the building blocks for creating a RAG application such as a question answering chatbot. We use a combination of different AWS and Oracle services including Amazon Bedrock, an easy way to build and scale generative AI applications with foundation models. We use Amazon Titan for text embeddings and Anthropic's Claude on Amazon Bedrock as our LLM and Oracle AI Database 26ai as our vector database. The AI chat assistant application is deployed on an Amazon Elastic Compute Cloud (Amazon EC2) instance in a virtual private cloud (VPC) peered with an ODB network using ODB peering. An ODB network is a private, isolated network that hosts Oracle infrastructure within an AWS Availability Zone. ODB peering establishes private network connectivity between your ODB network and an Amazon VPC, enabling applications to communicate with Oracle databases as if they were on the same network. Access to Amazon Bedrock is granted to the EC2 instance through its associated AWS Identity and Access Management (IAM) role.

## Architecture

![Architecture](RAG-Architecture.png)

### How It Works

1. **Data Ingestion (PDF in this demo)**: Ingest PDFs into the app, which reads them and extract their text content. 
2. **Text Chunking**: Extracted text is divided into smaller chunks that can be processed effectively. Chunking the text is important for retrieval quality and rate-limit safety. 
3. **Generate Embeddings**: Applications uses Amazon Titan Text Embeddings v2 model from Amazon Bedrock to generate embeddings which are vector representations of the text chunks. 
4. **Vector store**: Store vectors and metadata in Oracle AI Database 26ai with Oracle Database@AWS (Oracle AI Vector Search). 
5. **User Question**: A user types a question in natural language in the chatbot. 
6. **Similarity Matching**: When the user asks a question, the app compares it with the text chunks and identifies the most semantically similar ones. 
7. **RAG**: Run retrieval augmented Q&A with Anthropic’s Claude 3 Sonnet model on Amazon Bedrock through an application built on the Streamlit UI. 
8. **Response**: The LLM generates a response based on the relevant content of the PDFs.

## Prerequisites

1. [Amazon Bedrock](https://aws.amazon.com/bedrock/) requires you to request access to its foundational models as a pre-requisite before you can start invoking the model using Bedrock APIs.Below we will configure [model access](https://docs.aws.amazon.com/bedrock/latest/userguide/model-access.html) in Amazon Bedrock in order to build and run generative AI applications. Amazon Bedrock provides a variety of foundation models from several providers such as AI21 Labs, Anthropic, Cohere, Meta, Stability AI, and Amazon.

## Deployment Steps

#### 1. Clone the GitHub repository

```bash
git clone https://github.com/aws-samples/sample-chatbot-bedrock-oracle-on-aws
cd ./sample-chatbot-bedrock-oracle-on-aws
```

#### 2. Navigate to the folder where you cloned the repository

```bash
cd ./sample-chatbot-bedrock-oracle-on-aws
```

#### 3. Create a .env file in your project directory to add your Oracle Database@AWS details. Your .env file should like the following code:**

```
-- Oracle Database Configuration
ORACLE_USER=<username>
ORACLE_PASSWORD=<password>
ORACLE_HOST=<Oracle-VM-HOSTNAME>
ORACLE_PORT=1521
ORACLE_SERVICE=<ORACLE-SERVICE-NAME>
    
-- AWS Configuration
AWS_DEFAULT_REGION=<REGION>
```
#### 4. The GitHub repository you cloned earlier includes the file requirements.txt, which has the required libraries you need to install for building the AI assistant application. Install the libraries by running the following command:**

```
pip install -r requirements.txt
```
    
#### Navigate to the cloned repository folder and verify the odbapp.py file and then run the following command:**

```
streamlit run odbapp.py --server.port 8080
```

## Cleanup

When no longer required make sure to delete the resources provisioned for this testing so that you don’t encounter charges for them. You can manually delete the Streamlit application and EC2 instance along with Oracle AI Database 26ai on Exadata database service if not used.

## Authors
- [Sharath Chandra Kampili](https://github.com/kampilis)
- [Yamuna Palasamudram](https://github.com/palasams)
- [Archana Sharma](https://github.com/arcshar)
