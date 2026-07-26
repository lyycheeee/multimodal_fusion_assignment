from feature_extractor import CLIPFeatureExtractor, cosine_similarity

extractor = CLIPFeatureExtractor()

text1 = "a dog running on grass"
text2 = "a puppy running outdoors"
text3 = "a red car on the road"

vec1 = extractor.extract_text_feature(text1)
vec2 = extractor.extract_text_feature(text2)
vec3 = extractor.extract_text_feature(text3)

sim12 = cosine_similarity(vec1, vec2)
sim13 = cosine_similarity(vec1, vec3)

print("text1:", text1)
print("text2:", text2)
print("text3:", text3)
print("sim(text1, text2) =", sim12)
print("sim(text1, text3) =", sim13)