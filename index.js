import "dotenv/config";
import { DocxLoader } from "@langchain/community/document_loaders/fs/docx";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";
import { MistralAIEmbeddings } from "@langchain/mistralai";
import { MemoryVectorStore } from "langchain/vectorstores/memory";
import { ChatMistralAI } from "@langchain/mistralai";
import { ChatPromptTemplate } from "@langchain/core/prompts";
import { createStuffDocumentsChain } from "langchain/chains/combine_documents";
import { createRetrievalChain } from "langchain/chains/retrieval";
import { ChromaClient } from "chromadb";
import express from "express";

const rag_Implement = async (query) => {
  const loader = new DocxLoader("GitHub Copilot Audit Checklist.docx");
  const splitter = new RecursiveCharacterTextSplitter({
    chunkSize: 250,
    chunkOverlap: 50,
  });
  const docs = await loader.load();
  const output = await splitter.createDocuments(
    docs.map((doc) => doc.pageContent)
  );

  const embeddings = new MistralAIEmbeddings({
    model: "mistral-embed",
    apiKey: process.env.MISTRAL_API_KEY,
  });

  function chunkArray(arr, size) {
    const res = [];
    for (let i = 0; i < arr.length; i += size) {
      res.push(arr.slice(i, i + size));
    }
    return res;
  }

  const texts = output.map((doc) => doc.pageContent);
  const batchSize = 10;
  const batches = chunkArray(texts, batchSize);

  let allEmbeddings = [];
  for (const batch of batches) {
    console.log("Batch");
    const batchEmbeddings = await embeddings.embedDocuments(batch);
    allEmbeddings = allEmbeddings.concat(batchEmbeddings);
  }

  // const vectorstore = new MemoryVectorStore(
  //   allEmbeddings.map((e, i) => ({ pageContent: texts[i], embedding: e }))
  // );
  const vectorstore = await MemoryVectorStore.fromDocuments(output, embeddings);

  const retriever = vectorstore.asRetriever({ k: 5 });

  const llm = new ChatMistralAI({
    apiKey: process.env.MISTRAL_API_KEY,
    modelName: "mistral-small",
    temperature: 0.5,
  });

  const prompt = ChatPromptTemplate.fromTemplate(`
            Use the following context to provide a detailed response. Structure your answer with the following sections:
            1. Installation & Configuration
            2. Access Control & Security
            3. Workspace Setup
            4. GDPR & Compliance
            5. Developer Guidelines
            6. Monitoring & Maintenance

            Context:
            {context}

            Question:
            {input}

            For each section, provide specific actionable steps from the checklist.`);
  const docChain = await createStuffDocumentsChain({ llm, prompt });
  const chain = await createRetrievalChain({
    retriever,
    combineDocsChain: docChain,
  });

  const response = await chain.invoke({
    input: query,
  });
  console.log("Response from RAG:", response.answer);

  return response;
};

const app = express();
app.use(express.json());
app.post("/query", async (req, res) => {
  const { query } = req.body;

  const response = await rag_Implement(query);

  res.json({
    status: 200,
    message: {
      input: response.input,
      response: response.answer,
    },
  });
});

app.listen(3000, () => {
  console.log("App Listening on http://localhost:3000/query");
});
