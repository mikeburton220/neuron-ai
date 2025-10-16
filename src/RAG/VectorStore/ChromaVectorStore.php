<?php

declare(strict_types=1);

namespace NeuronAI\RAG\VectorStore;

use GuzzleHttp\Client;
use GuzzleHttp\RequestOptions;
use NeuronAI\RAG\Document;
use NeuronAI\RAG\VectorSimilarity;

class ChromaVectorStore implements VectorStoreInterface
{
    protected Client $client;
    protected string $collectionId;
    protected string $baseUri;

    public function __construct(
        protected string $collection,
        protected string $host = 'http://localhost:8000/api/v2',
        protected string $tenant = 'default_tenant',
        protected string $database = 'default_database',
        protected int $topK = 5,
    ) {
        //Base URI
        $this->baseUri = \trim($this->host, '/').(\str_contains($this->host, 'api') ? '' : '/api/v2') . "/tenants/{$this->tenant}/databases/{$this->database}/collections";

        // Get collection ID
        $result = new Client()->get("$this->baseUri/$this->collection")->getBody();
            if($result === null) {
                throw new \InvalidArgumentException("Invalid Collection type or value: $this->collection");
            }

            $resultArray = json_decode($result->getContents(), true);

            if(!empty($resultArray['error'])) {
                throw new \InvalidArgumentException("Collection $this->collection doesn't exist.");
            }

        $this->collectionId = (string) $resultArray['id'];

    }

    protected function getClient(): Client
    {
        return $this->client ?? $this->client = new Client([
            'base_uri' => "$this->baseUri/$this->collectionId/",
            'headers' => [
                'Content-Type' => 'application/json',
            ]
        ]);
    }

    public function addDocument(Document $document): VectorStoreInterface
    {
        return $this->addDocuments([$document]);
    }

    public function deleteBySource(string $sourceType, string $sourceName): VectorStoreInterface
    {
        $this->getClient()->post('delete', [
            RequestOptions::JSON => [
                'where' => [
                    'sourceType' => $sourceType,
                    'sourceName' => $sourceName,
                ]
            ]
        ]);

        return $this;
    }

    public function addDocuments(array $documents): VectorStoreInterface
    {
        $this->getClient()->post('upsert', [
            RequestOptions::JSON => $this->mapDocuments($documents),
        ]);

        return $this;
    }

    public function similaritySearch(array $embedding): iterable
    {
        $response = $this->getClient()->post('query', [
            RequestOptions::JSON => [
                'query_embeddings' => [$embedding],
                'n_results' => $this->topK,
            ]
        ])->getBody()->getContents();

        $response = \json_decode($response, true);

        // Map the result
        $size = \count($response['distances']);
        $result = [];
        for ($i = 0; $i < $size; $i++) {
            $document = new Document();
            $document->id = $response['ids'][$i][0] ?? \uniqid();
            $document->embedding = $response['embeddings'][$i][0] ?? [];
            $document->content = $response['documents'][$i][0] ?? '';
            $document->sourceType = $response['metadatas'][$i][0]['sourceType'] ?? null;
            $document->sourceName = $response['metadatas'][$i][0]['sourceName'] ?? null;
            $document->score = VectorSimilarity::similarityFromDistance($response['distances'][$i][0]);

            foreach ($response['metadatas'][$i][0] as $name => $value) {
                if (!\in_array($name, ['content', 'sourceType', 'sourceName', 'score', 'embedding', 'id'])) {
                    $document->addMetadata($name, $value);
                }
            }

            $result[] = $document;
        }

        return $result;
    }

    /**
     * @param Document[] $documents
     */
    protected function mapDocuments(array $documents): array
    {
        $payload = [
            'ids' => [],
            'documents' => [],
            'embeddings' => [],
            'metadatas' => [],
        ];

        foreach ($documents as $document) {
            $payload['ids'][] = (string) $document->getId();
            $payload['documents'][] = $document->getContent();
            $payload['embeddings'][] = $document->getEmbedding();
            $payload['metadatas'][] = [
                'sourceType' => $document->getSourceType(),
                'sourceName' => $document->getSourceName(),
                ...$document->metadata,
            ];
        }

        return $payload;
    }
}
