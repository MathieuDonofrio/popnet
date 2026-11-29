---
id: REQ-0013
title: Tensor metadata queries
intents:
  - INT-0001
specifications: []
---

## Obligation

Tensor metadata queries shall provide the shape, element count, data type, and recorded operation. The element count shall equal the product of the dimension sizes.

The tensor byte count shall equal the allocation size requested for the tensor's data buffer, including storage layout and allocation padding. The byte count shall be zero for a null tensor.
