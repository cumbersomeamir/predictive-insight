
import { GoogleGenAI, Type } from "@google/genai";
import { Dataset, MLModel } from "../types";

// Note: API key is automatically injected via process.env.API_KEY
const ai = new GoogleGenAI({ apiKey: process.env.API_KEY });

/**
 * PHASE 1: Discovery & Synthesis
 * Scrapes the internet for raw information and synthesizes a structured feature-rich dataset.
 */
export const scrapeAndCreateDataset = async (question: string): Promise<Dataset> => {
  // 1. Broad Search using Google Search Grounding
  const searchResponse = await ai.models.generateContent({
    model: "gemini-3-flash-preview",
    contents: `Research task: Find real-time statistical data, market variables, and competing options to answer: "${question}". 
    Look for specific numeric values or indicators that can be used as features for training a decision model.`,
    config: {
      tools: [{ googleSearch: {} }],
    },
  });

  const rawInfo = searchResponse.text;
  const sources = searchResponse.candidates?.[0]?.groundingMetadata?.groundingChunks?.map((chunk: any) => ({
    uri: chunk.web?.uri || '',
    title: chunk.web?.title || 'Knowledge Source'
  })).filter((s: any) => s.uri) || [];

  // 2. Dataset Synthesis
  // CRITICAL: We avoid Type.OBJECT for dynamic keys (like row values) by using an array of key-value pairs.
  const datasetResponse = await ai.models.generateContent({
    model: "gemini-3-flash-preview",
    contents: `Context: ${rawInfo}\n\nObjective: Construct a synthetic tabular dataset (at least 8 rows) to solve: "${question}".
    
    Data Structure Requirements:
    - Features: List 4-5 key statistical variables found in research.
    - Rows: Each row must represent a candidate/scenario with a unique label and specific numeric values for all features.`,
    config: {
      responseMimeType: "application/json",
      responseSchema: {
        type: Type.OBJECT,
        required: ["name", "summary", "features", "rows"],
        properties: {
          name: { type: Type.STRING },
          summary: { type: Type.STRING },
          features: { type: Type.ARRAY, items: { type: Type.STRING } },
          rows: {
            type: Type.ARRAY,
            items: {
              type: Type.OBJECT,
              required: ["label", "dataPoints"],
              properties: {
                label: { type: Type.STRING },
                dataPoints: {
                  type: Type.ARRAY,
                  items: {
                    type: Type.OBJECT,
                    required: ["featureName", "featureValue"],
                    properties: {
                      featureName: { type: Type.STRING },
                      featureValue: { type: Type.NUMBER }
                    }
                  }
                }
              }
            }
          }
        }
      }
    }
  });

  const rawData = JSON.parse(datasetResponse.text);
  
  // Transform the structured array back into the Record<string, number> format the UI expects
  const rows = rawData.rows.map((r: any) => {
    const values: Record<string, number> = {};
    r.dataPoints.forEach((dp: any) => {
      values[dp.featureName] = dp.featureValue;
    });
    return {
      label: r.label,
      values
    };
  });

  return { 
    name: rawData.name,
    summary: rawData.summary,
    features: rawData.features,
    rows,
    sources 
  };
};

/**
 * PHASE 2: ML Model Training & Inference
 * Simulates a training process (weight optimization) on the synthesized dataset.
 */
export const trainModelOnData = async (question: string, dataset: Dataset): Promise<MLModel> => {
  const response = await ai.models.generateContent({
    model: "gemini-3-pro-preview",
    contents: `ML Engine Instruction:
    1. Analysis: Study the objective: "${question}".
    2. Training: Based on the dataset: ${JSON.stringify(dataset)}, optimize feature importance weights using a simulated gradient descent process.
    3. Evaluation: Score each candidate row by calculating the dot product of feature values and optimized weights.
    4. Validation: Verify consistency and generate model performance metrics.`,
    config: {
      responseMimeType: "application/json",
      thinkingConfig: { thinkingBudget: 32768 },
      responseSchema: {
        type: Type.OBJECT,
        required: ["accuracy", "weightMapping", "prediction", "confidence", "loss_curve", "inference_details", "top_candidates"],
        properties: {
          accuracy: { type: Type.NUMBER },
          confidence: { type: Type.NUMBER },
          prediction: { type: Type.STRING },
          inference_details: { type: Type.STRING },
          loss_curve: { 
            type: Type.ARRAY, 
            items: { type: Type.NUMBER }
          },
          weightMapping: {
            type: Type.ARRAY,
            items: {
              type: Type.OBJECT,
              required: ["feature", "importance"],
              properties: {
                feature: { type: Type.STRING },
                importance: { type: Type.NUMBER }
              }
            }
          },
          top_candidates: {
            type: Type.ARRAY,
            items: {
              type: Type.OBJECT,
              required: ["name", "score"],
              properties: {
                name: { type: Type.STRING },
                score: { type: Type.NUMBER }
              }
            }
          }
        }
      }
    }
  });

  const modelOutput = JSON.parse(response.text);

  // Transform weightMapping array back to weight Record
  const weights: Record<string, number> = {};
  modelOutput.weightMapping.forEach((wm: any) => {
    weights[wm.feature] = wm.importance;
  });

  return {
    accuracy: modelOutput.accuracy,
    confidence: modelOutput.confidence,
    prediction: modelOutput.prediction,
    inference_details: modelOutput.inference_details,
    loss: modelOutput.loss_curve,
    top_candidates: modelOutput.top_candidates,
    weights
  };
};
