# During-Training Qualitative Evolution (Best Layer L=12, `sliding_attention`)

How frozen `LiquidAI/LFM3-1.7B` learns to decode the exact same 5 raw test smells over Stage 2 training:

| Sample Location | Ground Truth | Epoch 0 | Epoch 3 | Epoch 6 |
| :--- | :--- | :--- | :--- | :--- |
| Apartment Setting 1: Kitchen | Scene: apartment. Material: glass. Object: coffee or tea. | We################################### | SceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneScene | SceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneScene |
| Mudd Pizza Shop | Scene: dining hall. Material: steel. Object: pizza. | We################################### | SceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneScene | SceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneScene |
| Upper Campus West Lawns | Scene: campus outdoors. Material: tree bark. Object: plant shrub. | We################################### | SceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneScene | SceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneScene |
| Avery Library 2 | Scene: library. Material: paper. Object: book. | We################################### | SceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneScene | SceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneScene |
| NWC Building 2 | Scene: campus building. Material: steel. Object: metal fixture. | We################################### | SceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneScene | SceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneSceneScene |
