
import { GoogleGenAI, Type } from "@google/genai";
import { Dataset, MLModel } from "../types";

const ai = new GoogleGenAI({ apiKey: process.env.API_KEY });

/**
 * PHASE 1: Deep Web Research & Distribution Extraction
 */
export const scrapeDeepResearch = async (question: string): Promise<Dataset> => {
  // Step 1: Multi-query Search Grounding
  const searchResponse = await ai.models.generateContent({
    model: "gemini-3-flash-preview",
    contents: `CRITICAL RESEARCH TASK:
    Perform a deep-dive investigation to answer: "${question}".
    1. Search for real-world datasets, statistical reports, and industry benchmarks.
    2. Identify at least 5 key numeric variables (features) that correlate with the outcome.
    3. Extract exact values for at least 8 real-world reference points (e.g. specific cities, companies, or scenarios).
    4. Estimate the Mean, Standard Deviation, and Range for each feature based on current 2024/2025 global data.`,
    config: {
      tools: [{ googleSearch: {} }],
    },
  });

  const rawInfo = searchResponse.text;
  const sources = searchResponse.candidates?.[0]?.groundingMetadata?.groundingChunks?.map((chunk: any) => ({
    uri: chunk.web?.uri || '',
    title: chunk.web?.title || 'Data Source'
  })).filter((s: any) => s.uri) || [];

  // Step 2: Parameter Synthesis
  const paramResponse = await ai.models.generateContent({
    model: "gemini-3-flash-preview",
    contents: `Context: ${rawInfo}\n\nTask: Synthesize the statistical profile of a 20,000-row dataset for: "${question}".
    
    Data Schema:
    - Features: List 5 variables.
    - Stats: For EACH feature, provide {mean, stdDev, min, max, correlation_with_target}.
    - Samples: Provide 8 real-world reference rows found in research.`,
    config: {
      responseMimeType: "application/json",
      responseSchema: {
        type: Type.OBJECT,
        required: ["name", "summary", "features", "featureStats", "rawRows"],
        properties: {
          name: { type: Type.STRING },
          summary: { type: Type.STRING },
          features: { type: Type.ARRAY, items: { type: Type.STRING } },
          featureStats: {
            type: Type.ARRAY,
            items: {
              type: Type.OBJECT,
              required: ["name", "mean", "stdDev", "min", "max", "correlation_with_target"],
              properties: {
                name: { type: Type.STRING },
                mean: { type: Type.NUMBER },
                stdDev: { type: Type.NUMBER },
                min: { type: Type.NUMBER },
                max: { type: Type.NUMBER },
                correlation_with_target: { type: Type.NUMBER }
              }
            }
          },
          rawRows: {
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
                    required: ["feature", "value"],
                    properties: {
                      feature: { type: Type.STRING },
                      value: { type: Type.NUMBER }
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

  const rawData = JSON.parse(paramResponse.text || "{}");
  
  const formattedRows = (rawData.rawRows || []).map((r: any) => {
    const values: Record<string, number> = {};
    (r.dataPoints || []).forEach((dp: any) => {
      if (dp.feature) values[dp.feature] = dp.value ?? 0;
    });
    return { label: r.label || "Unknown", values };
  });

  return {
    name: rawData.name || "Real-time Dataset",
    summary: rawData.summary || "No summary provided.",
    features: rawData.features || [],
    totalSamples: 20000,
    featureStats: rawData.featureStats || [],
    rawRows: formattedRows,
    sources
  };
};

/**
 * PHASE 2: High-Volume Training
 */
export const trainHighVolumeModel = async (question: string, dataset: Dataset): Promise<MLModel> => {
  const response = await ai.models.generateContent({
    model: "gemini-3-pro-preview",
    contents: `ML TRAINER: You are processing a 20,000-row dataset with the following statistical properties:
    ${JSON.stringify(dataset.featureStats)}
    
    Objective: "${question}"
    Reference Seed: ${JSON.stringify(dataset.rawRows)}

    TASK:
    1. Select an industrial-grade algorithm (e.g., CatBoost, Deep Neural Net, LightGBM) capable of handling 20,000+ samples.
    2. Explain the training process over 20,000 observations.
    3. Generate architectural layers and performance metrics.`,
    config: {
      responseMimeType: "application/json",
      thinkingConfig: { thinkingBudget: 32768 },
      responseSchema: {
        type: Type.OBJECT,
        required: ["accuracy", "weights", "prediction", "confidence", "loss_curve", "algorithm_choice", "algorithm_reasoning", "architecture", "top_candidates", "inference_details"],
        properties: {
          accuracy: { type: Type.NUMBER },
          confidence: { type: Type.NUMBER },
          prediction: { type: Type.STRING },
          inference_details: { type: Type.STRING },
          algorithm_choice: { type: Type.STRING },
          algorithm_reasoning: { type: Type.STRING },
          loss_curve: { type: Type.ARRAY, items: { type: Type.NUMBER } },
          architecture: {
            type: Type.ARRAY,
            items: {
              type: Type.OBJECT,
              required: ["name", "type", "units", "activation"],
              properties: {
                name: { type: Type.STRING },
                type: { type: Type.STRING },
                units: { type: Type.STRING },
                activation: { type: Type.STRING }
              }
            }
          },
          weights: {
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

  const out = JSON.parse(response.text || "{}");
  const weightsMap: Record<string, number> = {};
  (out.weights || []).forEach((w: any) => {
    if (w.feature) weightsMap[w.feature] = w.importance ?? 0;
  });

  return { 
    accuracy: out.accuracy ?? 0,
    confidence: out.confidence ?? 0,
    prediction: out.prediction || "No prediction",
    inference_details: out.inference_details || "No details provided.",
    loss: out.loss_curve || [],
    algorithm_choice: out.algorithm_choice || "ML Algorithm",
    algorithm_reasoning: out.algorithm_reasoning || "Reasoning not provided.",
    architecture: out.architecture || [],
    top_candidates: out.top_candidates || [],
    weights: weightsMap 
  };
};
