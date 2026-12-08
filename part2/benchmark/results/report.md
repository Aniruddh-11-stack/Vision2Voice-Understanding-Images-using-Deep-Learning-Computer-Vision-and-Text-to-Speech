# Captioning benchmark: Flickr8k test split (200 images)

| System | BLEU-1 | BLEU-4 | CIDEr | Words | Median s/image |
|---|---|---|---|---|---|
| Part 1 · VGG16 + LSTM | 0.404 | 0.076 | 0.256 | 9.5 | 0.14 |
| Part 2 · Qwen3-VL-2B (local, 4-bit) | 0.634 | 0.166 | 0.640 | 8.7 | 1.91 |

## Examples

**3385593926_d3e9c21170.jpg**  
- Human: the dogs are in the snow in front of a fence  
- Part 1 · VGG16 + LSTM: dogs are playing together in the snow  
- Part 2 · Qwen3-VL-2B (local, 4-bit): Two dobermans playfully wrestle in snow.  

**2677656448_6b7e7702af.jpg**  
- Human: a brown and white dog swimming towards some in the pool  
- Part 1 · VGG16 + LSTM: dog with ball in its mouth is running in shallow marsh  
- Part 2 · Qwen3-VL-2B (local, 4-bit): A small dog swims in blue pool water with a person nearby.  

**311146855_0b65fdb169.jpg**  
- Human: a man and a woman in festive costumes dancing  
- Part 1 · VGG16 + LSTM: words boy in red shirt is doing trick in his rollerskating  
- Part 2 · Qwen3-VL-2B (local, 4-bit): Two performers in vibrant costumes dance on the street.  

**1258913059_07c613f7ff.jpg**  
- Human: a couple of people sit outdoors at a table with an umbrella and talk  
- Part 1 · VGG16 + LSTM: people are standing on lawn outside of building  
- Part 2 · Qwen3-VL-2B (local, 4-bit): Three people sit at wooden picnic tables under umbrellas.  

**241347760_d44c8d3a01.jpg**  
- Human: a man is wearing a sooners red football shirt and helmet  
- Part 1 · VGG16 + LSTM: football players are competing on the field  
- Part 2 · Qwen3-VL-2B (local, 4-bit): Red jersey player stands on field, ready for play.  

**2654514044_a70a6e2c21.jpg**  
- Human: a brown dog running  
- Part 1 · VGG16 + LSTM: brown dog is playing with red ball in the grass  
- Part 2 · Qwen3-VL-2B (local, 4-bit): Golden dog runs joyfully across grass.  

**2339106348_2df90aa6a9.jpg**  
- Human: a girl with dark brown hair and eyes in a blue scarf is standing next to a girl in a fur edged coat  
- Part 1 · VGG16 + LSTM: girls bearing florida dolphin  
- Part 2 · Qwen3-VL-2B (local, 4-bit): Two women smile warmly at a crowd gathering.  

**256085101_2c2617c5d0.jpg**  
- Human: a dog with its mouth opened  
- Part 1 · VGG16 + LSTM: brown and white dog is laying on its hind legs  
- Part 2 · Qwen3-VL-2B (local, 4-bit): Brown and white dog yawns widely outdoors.  
