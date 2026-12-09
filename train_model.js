const https = require('https');
const fs = require('fs');

// Download CSV data
function downloadDataset() {
    return new Promise((resolve, reject) => {
        https.get('https://raw.githubusercontent.com/dD2405/Twitter_Sentiment_Analysis/master/train.csv', (res) => {
            let data = '';
            res.on('data', chunk => data += chunk);
            res.on('end', () => resolve(data));
        }).on('error', reject);
    });
}

// Parse CSV manually
function parseCSV(csvData) {
    const lines = csvData.split('\n');
    const records = [];
    
    for (let i = 1; i < lines.length; i++) {
        if (!lines[i].trim()) continue;
        
        const parts = lines[i].split(',');
        if (parts.length >= 2) {
            const label = parts[0].trim();
            const text = parts.slice(1).join(',').trim();
            if (text && label) {
                records.push({ label, text });
            }
        }
    }
    
    return records;
}

// Preprocess text
function preprocess(text) {
    text = text.toLowerCase();
    text = text.replace(/http\S+|www\S+|@\S+|#\S+/g, '');
    text = text.replace(/[^a-zA-Z\s]/g, '');
    const words = text.split(/\s+/).filter(w => w.length > 2);
    return words;
}

// Train Naive Bayes
async function trainModel() {
    try {
        console.log('Downloading dataset...');
        const csvData = await downloadDataset();
        
        console.log('Parsing CSV...');
        const records = parseCSV(csvData);
        console.log(`Total records: ${records.length}`);
        
        // Sample data if too large (for performance)
        const sampleSize = Math.min(records.length, 50000);
        const sampledRecords = records.slice(0, sampleSize);
        console.log(`Using ${sampleSize} samples for training`);
        
        // Build vocabulary and train
        const classWordCounts = {};
        const classCounts = {};
        const vocabulary = new Set();
        
        for (const record of sampledRecords) {
            const words = preprocess(record.text);
            const label = record.label;
            
            if (!classCounts[label]) {
                classCounts[label] = 0;
                classWordCounts[label] = {};
            }
            
            classCounts[label]++;
            
            for (const word of words) {
                vocabulary.add(word);
                classWordCounts[label][word] = (classWordCounts[label][word] || 0) + 1;
            }
        }
        
        const vocabArray = Array.from(vocabulary).sort();
        const classes = Object.keys(classCounts).sort();
        
        console.log(`\nVocabulary size: ${vocabArray.length}`);
        console.log(`Classes: ${classes.join(', ')}`);
        console.log(`Class distribution:`, classCounts);
        
        // Calculate probabilities
        const classPriors = {};
        const wordProbs = {};
        const totalSamples = sampledRecords.length;
        
        for (const cls of classes) {
            classPriors[cls] = classCounts[cls] / totalSamples;
            wordProbs[cls] = {};
            
            const totalWords = Object.values(classWordCounts[cls]).reduce((a, b) => a + b, 0);
            
            for (const word of vocabArray) {
                const wordCount = classWordCounts[cls][word] || 0;
                wordProbs[cls][word] = (wordCount + 1) / (totalWords + vocabArray.length);
            }
        }
        
        // Create model
        const modelData = {
            classes,
            classPriors,
            wordProbs,
            vocabulary: vocabArray,
            trainedOn: new Date().toISOString(),
            samplesUsed: sampleSize
        };
        
        // Save to JSON
        fs.writeFileSync('sentiment_model.json', JSON.stringify(modelData, null, 2));
        console.log('\nModel saved to sentiment_model.json');
        console.log(`File size: ${(fs.statSync('sentiment_model.json').size / 1024 / 1024).toFixed(2)} MB`);
        
        // Test predictions
        function predict(text) {
            const words = preprocess(text);
            const scores = {};
            
            for (const cls of classes) {
                scores[cls] = Math.log(classPriors[cls]);
                for (const word of words) {
                    if (wordProbs[cls][word]) {
                        scores[cls] += Math.log(wordProbs[cls][word]);
                    }
                }
            }
            
            const predictedClass = Object.keys(scores).reduce((a, b) => 
                scores[a] > scores[b] ? a : b
            );
            
            const maxScore = Math.max(...Object.values(scores));
            const sumExp = Object.values(scores).reduce((sum, s) => sum + Math.exp(s - maxScore), 0);
            const confidence = Math.exp(scores[predictedClass] - maxScore) / sumExp;
            
            return { predictedClass, confidence };
        }
        
        console.log('\n--- Testing Model ---');
        const testTexts = [
            "I love this product, it's amazing!",
            "This is terrible, I hate it",
            "It's okay, nothing special",
            "Best experience ever!",
            "Worst day of my life"
        ];
        
        for (const text of testTexts) {
            const { predictedClass, confidence } = predict(text);
            console.log(`Text: "${text}"`);
            console.log(`Prediction: ${predictedClass}, Confidence: ${(confidence * 100).toFixed(2)}%\n`);
        }
        
        console.log('Training complete!');
        
    } catch (error) {
        console.error('Error:', error.message);
    }
}

trainModel();
